"""Generate an illustrative grouped dataset and its complete PDF report.

Usage:  python examples/stats_report.py

The data are synthetic and deterministic. Outputs are written next to this
script: demo_data.csv and demo_stats_report.pdf.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from bioformulas import stats_summary


def make_demo_data(seed: int = 2026) -> pd.DataFrame:
    """Return a balanced, subject-paired three-treatment assay dataset."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    treatments = {
        "control": {"response_mV": 48.0, "yield_g_m2": 310.0, "biomass_mg": 42.0},
        "drug": {"response_mV": 56.0, "yield_g_m2": 352.0, "biomass_mg": 47.0},
        "vehicle": {"response_mV": 49.5, "yield_g_m2": 318.0, "biomass_mg": 43.0},
    }
    for subject in range(1, 16):
        subject_effect = rng.normal(0.0, 4.0)
        for treatment in ("control", "drug", "vehicle"):
            means = treatments[treatment]
            rows.append(
                {
                    "subject": f"S{subject:02d}",
                    "treatment": treatment,
                    "response_mV": means["response_mV"] + subject_effect + rng.normal(0, 4.2),
                    "yield_g_m2": means["yield_g_m2"] + subject_effect * 1.6 + rng.normal(0, 14.0),
                    "biomass_mg": means["biomass_mg"] + subject_effect * 0.3 + rng.normal(0, 2.8),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    here = Path(__file__).resolve().parent
    data = make_demo_data()
    data.to_csv(here / "demo_data.csv", index=False)

    report = stats_summary(
        data,
        output=here / "demo_stats_report.pdf",
        columns=["response_mV", "yield_g_m2", "biomass_mg"],
        group_column="treatment",
        comparisons=[("control", "drug"), ("control", "vehicle")],
        test="auto",                 # independent Welch t-tests here
        correction="holm",           # multiplicity-adjusted p-values
        alpha=0.05,
        units={"response_mV": "mV", "yield_g_m2": "g/m²", "biomass_mg": "mg"},
        title="Illustrative plant-growth assay",
        author="bioformulas example",
        plot_types=("histogram", "boxplot", "correlation"),
        correlation_method="pearson",
        max_groups_in_plot=3,
    )

    print(f"Wrote {report.output_path} ({report.metadata['pages']} pages)")
    print("\nDescriptive summary:")
    print(report.summary[["variable", "n", "mean", "median", "sd"]].to_string(index=False))
    print("\nComparisons:")
    print(
        report.comparisons[
            ["comparison_id", "outcome", "groups", "test", "p_value", "p_adjusted", "effect_size"]
        ].to_string(index=False)
    )
    print(f"\nDemo data: {here / 'demo_data.csv'}")


if __name__ == "__main__":
    main()
