"""Statistical summaries, hypothesis tests, and PDF report generation."""

from __future__ import annotations

import itertools
import math
import os
import tempfile
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from ._version import __version__
from .units import _real

__all__ = ["StatsReport", "stats_summary"]


@dataclass(frozen=True, slots=True)
class StatsReport:
    """Result of :func:`stats_summary`.

    Attributes
    ----------
    output_path:
        Absolute path of the generated PDF.
    summary:
        One row per numeric outcome with overall descriptive statistics.
    group_summary:
        One row per numeric outcome and observed group when ``group_column``
        was supplied; otherwise ``None``.
    comparisons:
        One row per requested comparison, including test statistics, raw and
        multiplicity-adjusted p-values, effect sizes, and status.
    metadata:
        Parameters and dataset facts used to build the report.
    """

    output_path: Path
    summary: pd.DataFrame
    group_summary: pd.DataFrame | None
    comparisons: pd.DataFrame
    metadata: dict[str, Any]


_DESCRIPTIVE_COLUMNS = [
    "n_total",
    "n",
    "missing",
    "mean",
    "median",
    "sd",
    "sem",
    "ci_low",
    "ci_high",
    "min",
    "q1",
    "q3",
    "max",
    "cv_percent",
]

_COMPARISON_COLUMNS = [
    "comparison_id",
    "outcome",
    "groups",
    "test",
    "alternative",
    "n_groups",
    "n_total",
    "n_pairs",
    "statistic",
    "p_value",
    "p_adjusted",
    "effect_size",
    "effect_size_type",
    "significant",
    "status",
    "notes",
]

_PLOT_TYPES = ("histogram", "boxplot", "correlation")
_TWO_SAMPLE_TESTS = {"student_t", "welch_t", "paired_t", "mann_whitney", "wilcoxon"}
_OMNIBUS_TESTS = {"anova", "welch_anova", "kruskal"}
_PAIRED_TESTS = {"paired_t", "wilcoxon"}
_ALL_TESTS = _TWO_SAMPLE_TESTS | _OMNIBUS_TESTS
_CORRECTIONS = {"none", "holm", "bonferroni", "fdr_bh", "fdr_by"}
_ALTERNATIVES = {"two-sided", "less", "greater"}
_CORRELATIONS = {"pearson", "spearman", "kendall"}
_EFFECT_TYPES = {
    "student_t": "cohen_d",
    "welch_t": "cohen_d",
    "paired_t": "cohen_dz",
    "mann_whitney": "rank_biserial",
    "wilcoxon": "matched_rank_biserial",
    "anova": "eta_squared",
    "welch_anova": "eta_squared",
    "kruskal": "epsilon_squared",
}
_TEST_LABELS = {
    "student_t": "Student t",
    "welch_t": "Welch t",
    "paired_t": "Paired t",
    "mann_whitney": "Mann-Whitney U",
    "wilcoxon": "Wilcoxon signed-rank",
    "anova": "One-way ANOVA",
    "welch_anova": "Welch ANOVA",
    "kruskal": "Kruskal-Wallis",
    "auto": "Auto",
    "none": "None",
    "holm": "Holm",
    "bonferroni": "Bonferroni",
    "fdr_bh": "Benjamini-Hochberg FDR",
    "fdr_by": "Benjamini-Yekutieli FDR",
}


class _NotEstimable(Exception):
    """Internal signal that a requested test cannot be computed reliably."""


def _is_sequence_item(value: Any) -> bool:
    return isinstance(value, (list, tuple, np.ndarray, pd.Index, pd.Series))


def _is_numeric_column(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_bool_dtype(series)
        and not pd.api.types.is_complex_dtype(series)
    )


def _parameter_name(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"{name} must be a non-empty string.")
    return value.strip()


def _validate_options(
    test: str,
    paired: bool,
    alternative: str,
    alpha: float,
    correction: str | None,
    plot_types: str | Sequence[str],
    correlation_method: str,
    bins: int | str,
    show_kde: bool,
    max_groups_in_plot: int,
    max_heatmap_variables: int,
    overwrite: bool,
) -> dict[str, Any]:
    test_key = _parameter_name(test, "test").lower()
    if test_key != "auto" and test_key not in _ALL_TESTS:
        raise ValueError(
            "test must be 'auto' or one of: " + ", ".join(sorted(_ALL_TESTS)) + "."
        )
    if not isinstance(paired, bool):
        raise TypeError("paired must be True or False.")
    alternative_key = _parameter_name(alternative, "alternative").lower()
    if alternative_key not in _ALTERNATIVES:
        raise ValueError("alternative must be 'two-sided', 'less', or 'greater'.")
    alpha_value = _real(alpha, "alpha")
    if not 0 < alpha_value < 1:
        raise ValueError("alpha must be greater than 0 and less than 1.")
    correction_key = "none" if correction is None else _parameter_name(correction, "correction").lower()
    if correction_key not in _CORRECTIONS:
        raise ValueError("correction must be one of: " + ", ".join(sorted(_CORRECTIONS)) + ".")
    if isinstance(plot_types, str):
        plots = (plot_types.strip().lower(),)
    else:
        try:
            plots = tuple(_parameter_name(item, "plot_types item").lower() for item in plot_types)
        except TypeError as exc:
            raise TypeError("plot_types must be a string or a sequence of strings.") from exc
    if any(item not in _PLOT_TYPES for item in plots):
        raise ValueError("plot_types entries must be among: " + ", ".join(_PLOT_TYPES) + ".")
    plot_values = tuple(dict.fromkeys(plots))
    correlation_key = _parameter_name(correlation_method, "correlation_method").lower()
    if correlation_key not in _CORRELATIONS:
        raise ValueError("correlation_method must be 'pearson', 'spearman', or 'kendall'.")
    if isinstance(bins, bool):
        raise TypeError("bins must be a positive integer or a numpy histogram bin rule string.")
    if isinstance(bins, (int, np.integer)):
        if int(bins) <= 0:
            raise ValueError("bins must be a positive integer.")
        bins_value: int | str = int(bins)
    elif isinstance(bins, str):
        bins_value = bins.strip().lower()
        allowed_bins = {"auto", "fd", "doane", "scott", "stone", "rice", "sturges", "sqrt"}
        if bins_value not in allowed_bins:
            raise ValueError("bins string must be one of: " + ", ".join(sorted(allowed_bins)) + ".")
    else:
        raise TypeError("bins must be a positive integer or a numpy histogram bin rule string.")
    if not isinstance(show_kde, bool):
        raise TypeError("show_kde must be True or False.")
    if isinstance(max_groups_in_plot, bool) or not isinstance(max_groups_in_plot, (int, np.integer)):
        raise TypeError("max_groups_in_plot must be a positive integer.")
    if int(max_groups_in_plot) < 1:
        raise ValueError("max_groups_in_plot must be at least 1.")
    if isinstance(max_heatmap_variables, bool) or not isinstance(max_heatmap_variables, (int, np.integer)):
        raise TypeError("max_heatmap_variables must be an integer of at least 2.")
    if int(max_heatmap_variables) < 2:
        raise ValueError("max_heatmap_variables must be at least 2.")
    if not isinstance(overwrite, bool):
        raise TypeError("overwrite must be True or False.")
    return {
        "test": test_key,
        "paired": paired,
        "alternative": alternative_key,
        "alpha": alpha_value,
        "correction": correction_key,
        "plot_types": plot_values,
        "correlation_method": correlation_key,
        "bins": bins_value,
        "show_kde": show_kde,
        "max_groups_in_plot": int(max_groups_in_plot),
        "max_heatmap_variables": int(max_heatmap_variables),
        "overwrite": overwrite,
    }


def _prepare_frame(
    data: pd.DataFrame,
    columns: str | Sequence[str] | None,
    group_column: str | None,
    pair_column: str | None,
    nonfinite: str,
) -> dict[str, Any]:
    if not isinstance(data, pd.DataFrame):
        raise TypeError("data must be a pandas DataFrame.")
    if data.shape[0] == 0:
        raise ValueError("data must contain at least one row.")
    if not data.columns.is_unique:
        raise ValueError("data must have unique column names.")
    if any(not isinstance(col, str) for col in data.columns):
        raise TypeError("All DataFrame column names must be strings.")
    if nonfinite not in {"raise", "drop"}:
        raise ValueError("nonfinite must be 'raise' or 'drop'.")
    for name, value in (("group_column", group_column), ("pair_column", pair_column)):
        if value is not None and (not isinstance(value, str) or value not in data.columns):
            raise ValueError(f"{name}={value!r} is not a column in data.")
    if group_column is not None and pair_column is not None and group_column == pair_column:
        raise ValueError("group_column and pair_column must be different columns.")
    if group_column is None and pair_column is not None:
        raise ValueError("pair_column can only be used together with group_column.")

    excluded = {name for name in (group_column, pair_column) if name is not None}
    if columns is None:
        outcomes = [
            col for col in data.columns if col not in excluded and _is_numeric_column(data[col])
        ]
        if not outcomes:
            raise ValueError(
                "No numeric outcome columns were found. Pass numeric columns in `columns`, "
                "or convert numeric-looking text columns with pandas before calling."
            )
    else:
        if isinstance(columns, str):
            requested = [columns]
        else:
            try:
                requested = list(columns)
            except TypeError as exc:
                raise TypeError("columns must be a column name or a sequence of column names.") from exc
        if not requested:
            raise ValueError("columns must contain at least one numeric column name.")
        if any(not isinstance(col, str) for col in requested):
            raise TypeError("columns entries must be strings.")
        if len(set(requested)) != len(requested):
            raise ValueError("columns must not contain duplicates.")
        missing = [col for col in requested if col not in data.columns]
        if missing:
            raise ValueError("columns not found in data: " + ", ".join(repr(col) for col in missing))
        conflicting = [col for col in requested if col in excluded]
        if conflicting:
            raise ValueError(
                "Outcome columns cannot also be used as group_column or pair_column: "
                + ", ".join(repr(col) for col in conflicting)
            )
        not_numeric = [col for col in requested if not _is_numeric_column(data[col])]
        if not_numeric:
            raise TypeError(
                "Requested outcome columns must be real numeric dtype (not bool, datetime, "
                "category, or text): " + ", ".join(repr(col) for col in not_numeric)
            )
        outcomes = requested

    arrays: dict[str, np.ndarray] = {}
    dropped_nonfinite = 0
    for col in outcomes:
        numeric = pd.to_numeric(data[col], errors="raise")
        arr = np.asarray(numeric.to_numpy(dtype="float64", na_value=np.nan), dtype="float64").copy()
        inf_mask = np.isinf(arr)
        if bool(inf_mask.any()):
            if nonfinite == "raise":
                raise ValueError(
                    f"Column {col!r} contains infinite values. Clean them, or pass nonfinite='drop' "
                    "to treat them as missing in the analysis."
                )
            dropped_nonfinite += int(inf_mask.sum())
            arr[inf_mask] = np.nan
        arrays[col] = arr

    group_values: pd.Series | None = None
    group_order: list[str] | None = None
    excluded_missing_group = 0
    if group_column is not None:
        raw_group = data[group_column]
        mask = raw_group.notna()
        try:
            nonmissing = raw_group.dropna()
            string_values = nonmissing.astype(str)
            if nonmissing.nunique(dropna=True) != string_values.nunique(dropna=True):
                raise ValueError(
                    f"group_column {group_column!r} has distinct labels with the same text "
                    "representation; relabel the groups unambiguously."
                )
        except TypeError as exc:
            raise ValueError("group_column must contain hashable scalar labels.") from exc
        string_series = raw_group.astype(str).where(mask, other=None)
        try:
            group_order = sorted(set(string_series.dropna().tolist()))
        except TypeError as exc:
            raise ValueError("group labels must be orderable scalar values when converted to text.") from exc
        if not group_order:
            raise ValueError("group_column has no non-missing observed groups.")
        excluded_missing_group = int((~mask).sum())
        group_values = pd.Series(string_series.to_numpy(dtype=object), name="__group__")

    return {
        "outcomes": outcomes,
        "arrays": arrays,
        "group_values": group_values,
        "group_order": group_order,
        "dropped_nonfinite": dropped_nonfinite,
        "excluded_missing_group": excluded_missing_group,
    }


def _describe(values: np.ndarray, n_total: int, alpha: float) -> dict[str, float | int]:
    clean = values[np.isfinite(values)]
    n = int(clean.size)
    result: dict[str, float | int] = {
        "n_total": int(n_total),
        "n": n,
        "missing": int(n_total - n),
        "mean": math.nan,
        "median": math.nan,
        "sd": math.nan,
        "sem": math.nan,
        "ci_low": math.nan,
        "ci_high": math.nan,
        "min": math.nan,
        "q1": math.nan,
        "q3": math.nan,
        "max": math.nan,
        "cv_percent": math.nan,
    }
    if n == 0:
        return result
    mean = float(np.mean(clean))
    median = float(np.median(clean))
    q1, q3 = (float(v) for v in np.percentile(clean, [25.0, 75.0]))
    result.update(
        mean=mean,
        median=median,
        min=float(np.min(clean)),
        q1=q1,
        q3=q3,
        max=float(np.max(clean)),
    )
    if n >= 2:
        sd = float(np.std(clean, ddof=1))
        sem = sd / math.sqrt(n)
        critical = float(scipy_stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
        result.update(
            sd=sd,
            sem=sem,
            ci_low=mean - critical * sem,
            ci_high=mean + critical * sem,
            cv_percent=(sd / abs(mean) * 100.0) if mean != 0 else math.nan,
        )
    return result


def _descriptive_tables(prepared: dict[str, Any], alpha: float, group_column: str | None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    outcomes: list[str] = prepared["outcomes"]
    arrays: dict[str, np.ndarray] = prepared["arrays"]
    n_rows = len(next(iter(arrays.values())))
    rows: list[dict[str, Any]] = []
    for variable in outcomes:
        rows.append({"variable": variable, **_describe(arrays[variable], n_rows, alpha)})
    summary = pd.DataFrame(rows, columns=["variable", *_DESCRIPTIVE_COLUMNS])

    if group_column is None:
        return summary, None
    groups: pd.Series = prepared["group_values"]
    order: list[str] = prepared["group_order"]
    grouped_rows: list[dict[str, Any]] = []
    for variable in outcomes:
        for group in order:
            mask = (groups == group).to_numpy()
            grouped_rows.append(
                {
                    "variable": variable,
                    "group": group,
                    **_describe(arrays[variable][mask], int(mask.sum()), alpha),
                }
            )
    group_summary = pd.DataFrame(grouped_rows, columns=["variable", "group", *_DESCRIPTIVE_COLUMNS])
    return summary, group_summary


def _parse_comparisons(comparisons: Any) -> Any:
    """Return None (no comparisons), 'all', or a list of label tuples."""
    if comparisons is None:
        return None
    if isinstance(comparisons, str):
        if comparisons.strip().lower() == "all":
            return "all"
        raise ValueError("comparisons must be 'all' or a sequence of group labels / column names.")
    try:
        items = list(comparisons)
    except TypeError as exc:
        raise TypeError("comparisons must be 'all' or a sequence of label sequences.") from exc
    if not items:
        return []
    if all(not _is_sequence_item(item) for item in items):
        parsed = [tuple(items)]
    elif all(_is_sequence_item(item) for item in items):
        parsed = [tuple(item) for item in items]
    else:
        raise ValueError(
            "comparisons must be one label sequence such as ['A', 'B'], or a sequence "
            "of label sequences such as [('A', 'B'), ('A', 'C')]."
        )
    result: list[tuple[str, ...]] = []
    for labels in parsed:
        if len(labels) < 2:
            raise ValueError("Every comparison must contain at least two labels.")
        try:
            text_labels = tuple(str(label) for label in labels)
        except Exception as exc:  # pragma: no cover - extremely unusual label object
            raise ValueError("Comparison labels must be scalar values.") from exc
        if len(set(text_labels)) != len(text_labels):
            raise ValueError(f"Comparison labels must be distinct; got {text_labels!r}.")
        result.append(text_labels)
    return result


def _comparison_specs(
    prepared: dict[str, Any],
    comparisons: Any,
    *,
    test: str,
    paired: bool,
    group_column: str | None,
    pair_column: str | None,
) -> list[tuple[str, str, tuple[str, ...]]]:
    """Return (kind, outcome or '(wide)', labels) for every requested test."""
    parsed = _parse_comparisons(comparisons)
    if parsed is None or parsed == []:
        return []
    outcomes: list[str] = prepared["outcomes"]
    group_order: list[str] | None = prepared["group_order"]
    specs: list[tuple[str, str, tuple[str, ...]]] = []
    if group_column is not None:
        assert group_order is not None
        if parsed == "all":
            if test in _OMNIBUS_TESTS:
                raw = [tuple(group_order)]
            else:
                raw = [tuple(pair) for pair in itertools.combinations(group_order, 2)]
                if not raw:
                    raise ValueError("comparisons='all' requires at least two observed groups.")
        else:
            raw = parsed
        for labels in raw:
            unknown = [label for label in labels if label not in group_order]
            if unknown:
                raise ValueError(
                    "Comparison group label(s) not found in group_column: "
                    + ", ".join(repr(label) for label in unknown)
                    + ". Observed groups: "
                    + ", ".join(repr(label) for label in group_order)
                    + "."
                )
            for outcome in outcomes:
                specs.append(("group", outcome, tuple(labels)))
        # Pairing requirements depend on the resolved test for each comparison.
        for _, _, labels in specs:
            resolved = _resolve_test(test, len(labels), paired)
            if resolved in _PAIRED_TESTS and pair_column is None:
                raise ValueError(
                    "Paired tests with group_column require pair_column='<subject id column>'. "
                    "This prevents accidental pairing by row order."
                )
        return specs

    # Wide format: labels are outcome column names.
    if parsed == "all":
        if test in _OMNIBUS_TESTS:
            if len(outcomes) < 2:
                raise ValueError("comparisons='all' requires at least two numeric columns.")
            raw = [tuple(outcomes)]
        else:
            raw = [tuple(pair) for pair in itertools.combinations(outcomes, 2)]
            if not raw:
                raise ValueError("comparisons='all' requires at least two numeric columns.")
    else:
        raw = parsed
    for labels in raw:
        unknown = [label for label in labels if label not in outcomes]
        if unknown:
            raise ValueError(
                "Comparison column(s) not found among selected numeric outcomes: "
                + ", ".join(repr(label) for label in unknown)
                + ". Selected outcomes: "
                + ", ".join(repr(label) for label in outcomes)
                + "."
            )
        specs.append(("wide", "(wide)", tuple(labels)))
    return specs


def _resolve_test(requested: str, n_groups: int, paired: bool) -> str:
    if requested == "auto":
        if n_groups == 2:
            return "paired_t" if paired else "welch_t"
        if paired:
            raise ValueError(
                "Paired omnibus/repeated-measures tests are not supported. Use paired=False, "
                "or request pairwise comparisons with test='auto' and a pair_column."
            )
        return "anova"
    if requested in _TWO_SAMPLE_TESTS:
        if n_groups != 2:
            raise ValueError(
                f"test={requested!r} is a two-group test, but the comparison has {n_groups} groups. "
                "Use test='anova', 'welch_anova', or 'kruskal', or request pairwise comparisons."
            )
        return requested
    if requested in _OMNIBUS_TESTS:
        if paired:
            raise ValueError(
                "Paired omnibus/repeated-measures tests are not supported. Use paired=False, "
                "or request pairwise comparisons with test='auto' and a pair_column."
            )
        if n_groups < 2:
            raise ValueError("Omnibus tests require at least two groups.")
        return requested
    raise ValueError(f"Unknown test {requested!r}.")


def _finite(values: np.ndarray) -> np.ndarray:
    return values[np.isfinite(values)]


def _extract_paired_columns(
    frame: pd.DataFrame, labels: tuple[str, ...]
) -> tuple[list[np.ndarray], str]:
    first = labels[0]
    second = labels[1]
    both = np.isfinite(frame[first].to_numpy()) & np.isfinite(frame[second].to_numpy())
    dropped = int((~both).sum())
    a = frame.loc[both, first].to_numpy(dtype=float)
    b = frame.loc[both, second].to_numpy(dtype=float)
    note = f"{dropped} row(s) excluded because one or both paired columns were missing." if dropped else ""
    return [a, b], note


def _extract_paired_groups(
    frame: pd.DataFrame,
    labels: tuple[str, ...],
    pair_column: str,
) -> tuple[list[np.ndarray], str]:
    first, second = labels
    subset = frame.loc[
        frame["__group__"].isin(labels)
        & frame["__pair__"].notna()
        & frame["__value__"].notna(),
        ["__pair__", "__group__", "__value__"],
    ]
    if subset.duplicated(["__pair__", "__group__"]).any():
        raise ValueError(
            "Paired comparison found duplicate outcome values for the same pair_column value "
            "and group. Ensure pair_column identifies each subject/block uniquely within a group."
        )
    if subset.empty:
        return [np.array([], dtype=float), np.array([], dtype=float)], "No complete pairs remained."
    try:
        pivot = subset.pivot(index="__pair__", columns="__group__", values="__value__")
    except (TypeError, ValueError) as exc:
        raise ValueError("pair_column must contain hashable, unique-within-group identifiers.") from exc
    pivot = pivot.reindex(columns=[first, second])
    complete = pivot.dropna(subset=[first, second], how="any")
    incomplete = int(len(pivot) - len(complete))
    note = f"{incomplete} incomplete pair(s) excluded (missing a group or outcome value)." if incomplete else ""
    return [
        complete[first].to_numpy(dtype=float),
        complete[second].to_numpy(dtype=float),
    ], note


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    n_a, n_b = len(a), len(b)
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled = ((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2)
    if pooled <= 0:
        return math.nan
    return (float(np.mean(a)) - float(np.mean(b))) / math.sqrt(pooled)


def _eta_squared(groups: list[np.ndarray]) -> float:
    all_values = np.concatenate(groups)
    grand_mean = float(np.mean(all_values))
    ss_total = float(np.sum((all_values - grand_mean) ** 2))
    if ss_total <= 0:
        return math.nan
    ss_between = float(sum(len(group) * (float(np.mean(group)) - grand_mean) ** 2 for group in groups))
    return ss_between / ss_total


def _two_sample_test(
    test: str, a: np.ndarray, b: np.ndarray, alternative: str
) -> tuple[float, float, float, str]:
    """Return (statistic, p_value, effect_size, effect_type)."""
    if len(a) < 2 or len(b) < 2:
        raise _NotEstimable("Each group needs at least two finite observations for this test.")
    if test in {"student_t", "welch_t"}:
        var_a = float(np.var(a, ddof=1))
        var_b = float(np.var(b, ddof=1))
        if var_a == 0 and var_b == 0:
            raise _NotEstimable("Both groups have zero variance, so the t statistic is undefined.")
        result = scipy_stats.ttest_ind(
            a, b, equal_var=(test == "student_t"), alternative=alternative
        )
        stat = float(result.statistic)
        p_value = float(result.pvalue)
        effect = _cohens_d(a, b)
        return stat, p_value, effect, _EFFECT_TYPES[test]
    if test == "paired_t":
        diff = a - b
        if np.all(diff == 0):
            raise _NotEstimable("All paired differences are zero, so the paired t statistic is undefined.")
        result = scipy_stats.ttest_rel(a, b, alternative=alternative)
        stat = float(result.statistic)
        p_value = float(result.pvalue)
        sd_diff = float(np.std(diff, ddof=1))
        effect = float(np.mean(diff)) / sd_diff if sd_diff > 0 else math.nan
        return stat, p_value, effect, _EFFECT_TYPES[test]
    if test == "mann_whitney":
        result = scipy_stats.mannwhitneyu(a, b, alternative=alternative, method="auto")
        stat = float(result.statistic)
        p_value = float(result.pvalue)
        effect = 2.0 * stat / (len(a) * len(b)) - 1.0
        return stat, p_value, effect, _EFFECT_TYPES[test]
    if test == "wilcoxon":
        diff = a - b
        nonzero = diff[diff != 0]
        if nonzero.size == 0:
            raise _NotEstimable("All paired differences are zero, so the signed-rank test is undefined.")
        ranks = scipy_stats.rankdata(np.abs(nonzero))
        positive = float(np.sum(ranks[nonzero > 0]))
        negative = float(np.sum(ranks[nonzero < 0]))
        effect = (positive - negative) / (positive + negative)
        result = scipy_stats.wilcoxon(
            a, b, alternative=alternative, zero_method="wilcox", correction=False, method="auto"
        )
        return float(result.statistic), float(result.pvalue), effect, _EFFECT_TYPES[test]
    raise ValueError(f"Not a two-sample test: {test!r}.")


def _omnibus_test(
    test: str, groups: list[np.ndarray]
) -> tuple[float, float, float, str]:
    """Return (statistic, p_value, effect_size, effect_type)."""
    if any(len(group) < 2 for group in groups):
        raise _NotEstimable("Each group needs at least two finite observations for this test.")
    variances = [float(np.var(group, ddof=1)) for group in groups]
    means = [float(np.mean(group)) for group in groups]
    sizes = [len(group) for group in groups]
    k = len(groups)
    n_total = sum(sizes)
    eta = _eta_squared(groups)
    if test == "anova":
        ss_within = sum((size - 1) * variance for size, variance in zip(sizes, variances))
        if ss_within <= 0:
            raise _NotEstimable("Within-group variance is zero, so the ANOVA F statistic is undefined.")
        result = scipy_stats.f_oneway(*groups)
        return float(result.statistic), float(result.pvalue), eta, _EFFECT_TYPES[test]
    if test == "welch_anova":
        if any(variance <= 0 for variance in variances):
            raise _NotEstimable("Welch ANOVA requires positive variance in every group.")
        weights = np.asarray([size / variance for size, variance in zip(sizes, variances)], dtype=float)
        weight_sum = float(np.sum(weights))
        weighted_mean = float(np.sum(weights * np.asarray(means)) / weight_sum)
        a_term = float(np.sum(weights * (np.asarray(means) - weighted_mean) ** 2))
        b_term = float(np.sum((1.0 - weights / weight_sum) ** 2 / (np.asarray(sizes) - 1.0)))
        if b_term <= 0:
            raise _NotEstimable("Welch ANOVA denominator is zero; the test is undefined.")
        f_stat = (a_term / (k - 1.0)) / (1.0 + 2.0 * (k - 2.0) / (k * k - 1.0) * b_term)
        df2 = (k * k - 1.0) / (3.0 * b_term)
        p_value = float(scipy_stats.f.sf(f_stat, k - 1.0, df2))
        return float(f_stat), p_value, eta, _EFFECT_TYPES[test]
    if test == "kruskal":
        all_values = np.concatenate(groups)
        if np.all(all_values == all_values[0]):
            raise _NotEstimable("All observations are identical, so the Kruskal-Wallis statistic is undefined.")
        result = scipy_stats.kruskal(*groups)
        stat = float(result.statistic)
        p_value = float(result.pvalue)
        epsilon = max(0.0, (stat - k + 1.0) / (n_total - k))
        return stat, p_value, float(epsilon), _EFFECT_TYPES[test]
    raise ValueError(f"Not an omnibus test: {test!r}.")


def _adjust_pvalues(p_values: np.ndarray, method: str) -> np.ndarray:
    """Adjust a vector of finite p-values using a standard multiplicity method."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    if m == 0 or method == "none":
        return p.copy()
    if method == "bonferroni":
        return np.minimum(1.0, p * m)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, m + 1, dtype=float)
    if method == "holm":
        adjusted_sorted = np.maximum.accumulate(np.minimum(1.0, ranked * (m - ranks + 1.0)))
    elif method in {"fdr_bh", "fdr_by"}:
        adjusted_sorted = np.minimum.accumulate((ranked * m / ranks)[::-1])[::-1]
        if method == "fdr_by":
            harmonic = float(np.sum(1.0 / np.arange(1, m + 1, dtype=float)))
            adjusted_sorted = np.minimum(1.0, adjusted_sorted * harmonic)
        adjusted_sorted = np.minimum(1.0, adjusted_sorted)
    else:
        raise ValueError(f"Unknown correction method {method!r}.")
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def _run_comparisons(
    prepared: dict[str, Any],
    specs: list[tuple[str, str, tuple[str, ...]]],
    *,
    test: str,
    paired: bool,
    alternative: str,
    correction: str,
    pair_column: str | None,
    raw_data: pd.DataFrame,
) -> pd.DataFrame:
    if not specs:
        return pd.DataFrame(columns=_COMPARISON_COLUMNS)
    arrays: dict[str, np.ndarray] = prepared["arrays"]
    groups: pd.Series | None = prepared["group_values"]
    base_frame = pd.DataFrame(arrays)
    if groups is not None:
        base_frame["__group__"] = groups.to_numpy()
    if pair_column is not None:
        base_frame["__pair__"] = raw_data[pair_column].reset_index(drop=True).to_numpy()

    rows: list[dict[str, Any]] = []
    for comparison_id, (kind, outcome, labels) in enumerate(specs, start=1):
        resolved = _resolve_test(test, len(labels), paired)
        notes: list[str] = []
        arrays_to_test: list[np.ndarray] = []
        try:
            if kind == "group":
                assert groups is not None
                if resolved in _PAIRED_TESTS:
                    assert pair_column is not None
                    pair_frame = pd.DataFrame(
                        {"__group__": groups.to_numpy(), "__pair__": base_frame["__pair__"].to_numpy(), "__value__": arrays[outcome]}
                    )
                    arrays_to_test, extraction_note = _extract_paired_groups(pair_frame, labels, pair_column)
                else:
                    group_values = groups.to_numpy()
                    arrays_to_test = [_finite(arrays[outcome][group_values == label]) for label in labels]
                    extraction_note = ""
            else:
                if resolved in _PAIRED_TESTS:
                    arrays_to_test, extraction_note = _extract_paired_columns(base_frame, labels)
                else:
                    arrays_to_test = [_finite(arrays[column]) for column in labels]
                    extraction_note = ""
            if extraction_note:
                notes.append(extraction_note)
        except _NotEstimable as exc:
            arrays_to_test = []
            notes.append(str(exc))

        n_total = int(sum(len(array) for array in arrays_to_test))
        n_pairs = int(len(arrays_to_test[0])) if resolved in _PAIRED_TESTS and arrays_to_test else math.nan
        statistic = math.nan
        p_value = math.nan
        effect_size = math.nan
        effect_type = _EFFECT_TYPES[resolved]
        status = "not_estimable"
        if not notes or arrays_to_test:
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    if resolved in _TWO_SAMPLE_TESTS:
                        statistic, p_value, effect_size, effect_type = _two_sample_test(
                            resolved, arrays_to_test[0], arrays_to_test[1], alternative
                        )
                    else:
                        statistic, p_value, effect_size, effect_type = _omnibus_test(
                            resolved, arrays_to_test
                        )
                warning_text = "; ".join(str(item.message) for item in caught).strip()
                if warning_text:
                    notes.append("SciPy warning: " + warning_text)
                if math.isfinite(p_value):
                    status = "ok"
                else:
                    notes.append("The test did not return a finite p-value; do not interpret the result.")
                    statistic = math.nan
                    p_value = math.nan
                    effect_size = math.nan
            except _NotEstimable as exc:
                notes.append(str(exc))
                statistic = effect_size = math.nan
            except (ValueError, FloatingPointError) as exc:
                notes.append("Test could not be computed: " + str(exc))
                statistic = p_value = effect_size = math.nan
        rows.append(
            {
                "comparison_id": comparison_id,
                "outcome": outcome,
                "groups": tuple(labels),
                "test": resolved,
                "alternative": alternative,
                "n_groups": len(labels),
                "n_total": n_total,
                "n_pairs": n_pairs,
                "statistic": statistic,
                "p_value": p_value,
                "p_adjusted": math.nan,
                "effect_size": effect_size,
                "effect_size_type": effect_type,
                "significant": False,
                "status": status,
                "notes": " ".join(part for part in notes if part).strip(),
            }
        )
    comparisons = pd.DataFrame(rows, columns=_COMPARISON_COLUMNS)
    valid_mask = (comparisons["status"] == "ok") & np.isfinite(comparisons["p_value"].to_numpy(dtype=float))
    if valid_mask.any():
        adjusted = _adjust_pvalues(comparisons.loc[valid_mask, "p_value"].to_numpy(dtype=float), correction)
        comparisons.loc[valid_mask, "p_adjusted"] = adjusted
    return comparisons


def stats_summary(
    data: pd.DataFrame,
    *,
    output: str | os.PathLike[str] = "stats_summary.pdf",
    columns: str | Sequence[str] | None = None,
    group_column: str | None = None,
    pair_column: str | None = None,
    comparisons: Sequence[Any] | str | None = None,
    test: str = "auto",
    paired: bool = False,
    alternative: str = "two-sided",
    alpha: float = 0.05,
    correction: str | None = "holm",
    title: str = "Statistical Summary",
    author: str = "bioformulas",
    units: Mapping[str, str] | None = None,
    plot_types: str | Sequence[str] = ("histogram", "boxplot", "correlation"),
    correlation_method: str = "pearson",
    bins: int | str = "auto",
    show_kde: bool = True,
    max_groups_in_plot: int = 8,
    max_heatmap_variables: int = 12,
    overwrite: bool = True,
    nonfinite: str = "raise",
) -> StatsReport:
    """Summarise numeric DataFrame columns and generate a chart-rich PDF report.

    The report includes a dataset profile, descriptive statistics, optional
    group comparisons with raw and multiplicity-adjusted p-values, histograms,
    box plots, and a correlation heatmap. The input DataFrame is never modified.

    Parameters
    ----------
    data:
        A non-empty pandas DataFrame with unique, string column names. Numeric
        outcome columns are selected with ``columns`` or, by default, all real
        numeric columns except ``group_column``, ``pair_column``, and booleans.
        NaN values are allowed and handled by pairwise deletion per analysis;
        no values are imputed.
    output:
        Destination PDF path. The suffix must be ``.pdf``. Missing parent
        directories are created. Default ``"stats_summary.pdf"``.
    columns:
        Optional outcome column name or sequence of names. Explicit selections
        must be real numeric dtypes.
    group_column:
        Optional categorical column whose observed, non-missing values define
        groups for summaries and comparisons. Numeric dtypes are allowed for
        grouping but should encode categorical labels, not continuous data.
        Group labels are compared after conversion to text.
    pair_column:
        Optional subject/block identifier column, used only with ``group_column``
        and paired tests. Required for paired group comparisons. Within each
        group and outcome, pair IDs must be unique. Incomplete pairs (missing a
        group or an outcome) are excluded from that comparison and reported.
    comparisons:
        ``None`` (no tests), ``"all"``, one label sequence, or a sequence of
        label sequences. **With group_column**, labels are group levels; each
        comparison is run for every selected numeric outcome. **Without
        group_column**, labels are numeric column names in wide format and a
        comparison applies only to those columns. Two labels request a
        two-group test; three or more request an omnibus test. ``"all"`` means
        all pairwise tests for two-group/auto tests, or one omnibus across all
        levels/columns when an omnibus test is explicitly selected. A single
        pair is ``comparisons=["control", "treated"]``; multiple comparisons
        are ``comparisons=[("control", "drug"), ("control", "vehicle")]``.
    test:
        ``"auto"`` (default) chooses Welch's t-test for two unpaired groups and
        one-way ANOVA for three or more groups. With ``paired=True``, auto uses
        a paired t-test for two groups (and rejects omnibus/repeated-measures
        comparisons). Explicit choices: two-sample ``"student_t"``,
        ``"welch_t"``, ``"paired_t"``, ``"mann_whitney"``, ``"wilcoxon"``;
        omnibus ``"anova"``, ``"welch_anova"``, ``"kruskal"``. An explicit test
        controls the test; ``paired`` only affects ``test="auto"``. For a
        paired comparison across group_column, ``pair_column`` is required.
    paired:
        If True, ``test="auto"`` selects a paired t-test for two-group
        comparisons. Without group_column, two columns are paired row-by-row
        with incomplete rows dropped. With group_column, pair_column is
        required. Default False.
    alternative:
        ``"two-sided"`` (default), ``"less"``, or ``"greater"`` for the
        directional two-group tests. With group order (a, b) or wide columns
        (a, b), ``"less"`` tests whether a tends to be smaller than b;
        ``"greater"`` tests whether a tends to be larger. Omnibus tests are
        always non-directional; a directional alternative is rejected if any
        omnibus test is requested.
    alpha:
        Significance level and confidence-interval complement, strictly between
        0 and 1. Default 0.05. Confidence intervals use the t distribution with
        n - 1 degrees of freedom without multiplicity adjustment.
    correction:
        P-value multiplicity adjustment across all successfully computed
        comparisons: ``"holm"`` (default), ``"bonferroni"``, ``"fdr_bh"``
        (Benjamini-Hochberg), ``"fdr_by"`` (Benjamini-Yekutieli), or ``"none"``
        (or None). Raw ``p_value`` and corrected ``p_adjusted`` are both stored.
        A test is flagged significant when p_adjusted < alpha.
    title, author:
        PDF title and document author metadata/text. Defaults
        ``"Statistical Summary"`` and ``"bioformulas"``.
    units:
        Optional mapping ``{column_name: unit_label}`` used to display units
        beside variable names in the PDF tables, chart titles, and heatmap.
        Keys must be selected outcome columns. This is a presentation aid:
        the function does not convert DataFrame values between units, and it
        cannot infer units automatically from a DataFrame.
    plot_types:
        Sequence containing any of ``"histogram"``, ``"boxplot"``, and
        ``"correlation"``. Default includes all three. Pass an empty sequence
        to generate a text-and-table-only PDF. A single string is accepted.
    correlation_method:
        ``"pearson"`` (default), ``"spearman"``, or ``"kendall"`` for the
        correlation heatmap. Correlations use pairwise complete observations.
    bins:
        Histogram bins: a positive integer or a NumPy bin-rule string such as
        ``"auto"``, ``"fd"``, ``"sturges"``, ``"sqrt"``, or ``"scott"``.
    show_kde:
        If True (default), overlay Gaussian kernel density curves on histograms
        when a group or outcome has at least three values and non-zero range.
        Kernel density curves are descriptive smoothing aids, not inferential
        fits, and can be misleading for very small samples.
    max_groups_in_plot:
        Maximum number of groups (largest first) shown in grouped histograms
        and box plots. All groups remain in summaries, tests, and tables.
        Default 8.
    max_heatmap_variables:
        Maximum number of selected numeric outcomes shown in the correlation
        heatmap (taken in the order of ``columns``). Default 12. A note in the
        PDF appears when outcomes are omitted from that chart.
    overwrite:
        If True (default), replace an existing destination PDF atomically. If
        False, raise FileExistsError rather than overwriting it.
    nonfinite:
        ``"raise"`` (default) rejects infinite outcome values. ``"drop"`` treats
        positive/negative infinity as missing for summaries, tests, and plots
        and reports how many values were treated this way.

    Returns
    -------
    StatsReport
        Dataclass with ``output_path``, overall ``summary``, optional
        ``group_summary``, ``comparisons`` table, and ``metadata``.

    Notes
    -----
    Statistics operate on the numeric magnitudes supplied; unit labels affect
    display only. Do not compare columns recorded in different units without
    converting them first. Tests assume independent observations unless a
    paired test is chosen, and all tests carry distributional assumptions;
    inspect the plots and design of the study before interpreting p-values.
    Optional plot data are not exported as tables beyond the descriptive
    summaries. The PDF is for exploration and reporting, not a substitute for
    a prespecified statistical analysis plan.

    Examples
    --------
    >>> import pandas as pd
    >>> from bioformulas import stats_summary
    >>> df = pd.DataFrame({"control": [5.1, 5.4, 4.9], "drug": [6.2, 6.8, 6.5]})
    >>> report = stats_summary(df, comparisons=["control", "drug"], output="report.pdf")
    >>> report.comparisons[["test", "p_value", "p_adjusted"]].round(4)  # doctest: +SKIP
    """
    options = _validate_options(
        test, paired, alternative, alpha, correction, plot_types, correlation_method,
        bins, show_kde, max_groups_in_plot, max_heatmap_variables, overwrite,
    )
    title_value = _parameter_name(title, "title")
    author_value = _parameter_name(author, "author")
    output_path = Path(output).expanduser()
    if output_path.suffix.lower() != ".pdf":
        raise ValueError("output must be a path with a .pdf suffix.")
    output_path = output_path.resolve()
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"{output_path} already exists; pass overwrite=True to replace it.")
    if output_path.exists() and output_path.is_dir():
        raise IsADirectoryError(f"{output_path} is a directory, not a PDF file.")
    prepared = _prepare_frame(data, columns, group_column, pair_column, nonfinite)
    outcomes: list[str] = prepared["outcomes"]
    specs = _comparison_specs(
        prepared,
        comparisons,
        test=options["test"],
        paired=options["paired"],
        group_column=group_column,
        pair_column=pair_column,
    )
    if options["alternative"] != "two-sided":
        for _, _, labels in specs:
            resolved = _resolve_test(options["test"], len(labels), options["paired"])
            if resolved in _OMNIBUS_TESTS:
                raise ValueError(
                    "alternative='less'/'greater' is not available for omnibus tests; "
                    "use a two-group test or alternative='two-sided'."
                )

    unit_labels: dict[str, str] = {}
    if units is not None:
        if not isinstance(units, Mapping):
            raise TypeError("units must be a mapping of outcome column names to unit labels.")
        unknown_units = [key for key in units if key not in outcomes]
        if unknown_units:
            raise ValueError(
                "units contains keys that are not selected numeric outcome columns: "
                + ", ".join(repr(key) for key in unknown_units)
            )
        for key, value in units.items():
            if not isinstance(value, str) or not value.strip():
                raise TypeError(f"units[{key!r}] must be a non-empty string.")
            unit_labels[key] = value.strip()

    display_names = {
        col: (f"{col} ({unit_labels[col]})" if col in unit_labels else col) for col in outcomes
    }
    summary, group_summary = _descriptive_tables(prepared, options["alpha"], group_column)
    comparisons_frame = _run_comparisons(
        prepared,
        specs,
        test=options["test"],
        paired=options["paired"],
        alternative=options["alternative"],
        correction=options["correction"],
        pair_column=pair_column,
        raw_data=data,
    )
    if not comparisons_frame.empty:
        comparisons_frame["significant"] = (
            (comparisons_frame["status"] == "ok") & (comparisons_frame["p_adjusted"] < options["alpha"])
        )

    generated_at = datetime.now().astimezone()
    n_rows = int(len(data))
    missing_numeric_cells = int(sum(np.isnan(prepared["arrays"][col]).sum() for col in outcomes))
    n_groups = len(prepared["group_order"]) if prepared["group_order"] is not None else None
    n_completed = int((comparisons_frame["status"] == "ok").sum()) if not comparisons_frame.empty else 0
    n_requested = int(len(comparisons_frame))
    metadata: dict[str, Any] = {
        "title": title_value,
        "author": author_value,
        "generated_at": generated_at.isoformat(),
        "package_version": __version__,
        "n_rows": n_rows,
        "n_columns": int(data.shape[1]),
        "outcome_columns": list(outcomes),
        "n_outcomes": len(outcomes),
        "group_column": group_column,
        "pair_column": pair_column,
        "groups": list(prepared["group_order"]) if prepared["group_order"] is not None else None,
        "n_groups": n_groups,
        "alpha": options["alpha"],
        "test": options["test"],
        "paired": options["paired"],
        "alternative": options["alternative"],
        "correction": options["correction"],
        "comparisons_requested": n_requested,
        "comparisons_completed": n_completed,
        "comparisons_not_estimable": int(n_requested - n_completed),
        "plot_types": list(options["plot_types"]),
        "correlation_method": options["correlation_method"],
        "units": dict(unit_labels),
        "dropped_nonfinite": int(prepared["dropped_nonfinite"]),
        "missing_numeric_cells": missing_numeric_cells,
        "rows_with_missing_group": int(prepared["excluded_missing_group"]),
        "duplicate_rows": int(data.duplicated().sum()),
    }

    profile_rows = [
        ("Observations (rows)", f"{n_rows:,}"),
        ("Columns in input", f"{data.shape[1]:,}"),
        ("Numeric outcomes analysed", f"{len(outcomes):,}"),
        (
            "Groups observed",
            f"{n_groups:,}" if n_groups is not None else "Not grouped",
        ),
        (
            "Rows with missing group label",
            f"{prepared['excluded_missing_group']:,}" if group_column is not None else "Not applicable",
        ),
        ("Missing numeric cells (selected outcomes)", f"{missing_numeric_cells:,}"),
        ("Infinite values treated as missing", f"{prepared['dropped_nonfinite']:,}"),
        ("Duplicate rows", f"{metadata['duplicate_rows']:,}"),
        (
            "Comparisons completed / requested",
            f"{n_completed:,} / {n_requested:,}",
        ),
    ]
    context: dict[str, Any] = {
        "title": title_value,
        "author": author_value,
        "generated_at": generated_at,
        "profile_rows": profile_rows,
        "outcomes": outcomes,
        "arrays": prepared["arrays"],
        "group_values": prepared["group_values"],
        "group_order": prepared["group_order"],
        "display_names": display_names,
        "summary": summary,
        "group_summary": group_summary,
        "comparisons": comparisons_frame,
        "metadata": metadata,
        "plot_types": options["plot_types"],
        "correlation_method": options["correlation_method"],
        "bins": options["bins"],
        "show_kde": options["show_kde"],
        "max_groups_in_plot": options["max_groups_in_plot"],
        "max_heatmap_variables": options["max_heatmap_variables"],
        "alpha": options["alpha"],
        "correction": options["correction"],
        "alternative": options["alternative"],
        "test": options["test"],
        "paired": options["paired"],
        "group_column": group_column,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    from ._report import render_pdf

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.stem}-", suffix=".pdf", dir=str(output_path.parent)
    )
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        page_count = render_pdf(temporary_path, context)
        metadata["pages"] = page_count
        os.replace(temporary_path, output_path)
    except Exception:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    return StatsReport(
        output_path=output_path,
        summary=summary,
        group_summary=group_summary,
        comparisons=comparisons_frame,
        metadata=metadata,
    )
