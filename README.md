# bioformulas

**Unit-aware biology equations and an instant statistical PDF report for pandas DataFrames.**

`bioformulas` gives biologists a focused set of named equations they can import instead of retyping. It also turns a DataFrame into a polished PDF with descriptive statistics, hypothesis tests, effect sizes, histograms, box plots, and a correlation heatmap.

```python
from bioformulas import Q_, nernst_equation, stats_summary

# Plain numbers use each function's documented default units (here: mol/L, volts).
nernst_equation(140, 5)                         # 0.089058... V at 37 C

# Or give values their real units; conversions and dimensional checks are automatic.
nernst_equation(Q_(140, "mmol/L"), Q_(5, "mmol/L"), return_unit="mV")
# <Quantity(89.0587..., 'millivolt')>

# Summarise a DataFrame and generate a chart-rich PDF.
report = stats_summary(
    df,
    output="experiment_summary.pdf",
    group_column="treatment",
    comparisons=[("control", "drug"), ("control", "vehicle")],
    units={"yield": "g/m**2", "biomass": "mg"},
)
print(report.summary)
print(report.comparisons[["test", "p_value", "p_adjusted", "effect_size"]])
```

## Highlights

- **45 commonly used equations** in biochemistry, molecular biology, microbiology, population genetics, ecology, and physiology.
- **25+ optional test/plot controls** in `stats_summary`, including Welch, Student, paired t, Mann-Whitney, Wilcoxon, ANOVA, Welch ANOVA, and Kruskal-Wallis.
- **Units are first-class inputs.** Every physical formula accepts either a plain number in its canonical unit or a [Pint](https://pint.readthedocs.io/) quantity. Pass `return_unit` to receive a quantity in a unit of your choice.
- **PDF reports designed for reading.** Tables, colour, repeated headers, page numbers, embedded fonts, chart captions, test notes, and a methods section are included.
- **No silent guessing about missing data or multiplicity.** Raw and adjusted p-values are both reported, failed tests are retained as `not_estimable`, and the correction method is your choice.
- **Typed, documented, and tested.** Every formula has a docstring with parameter units, return units, and assumptions; the suite has 57 tests.

## Installation

Python 3.10 or newer is required.

From this checkout:

```bash
python -m pip install .
```

For development:

```bash
python -m pip install -e ".[dev]"
```

Once the project is published to a package index, installation is simply `pip install bioformulas`. The built wheel and source archive in [dist](dist) are ready for uploading; this repository does not publish them on your behalf.

The runtime dependencies are NumPy, pandas, SciPy, Matplotlib, ReportLab, and Pint.

## Units in 30 seconds

Two calling styles are supported.

```python
from bioformulas import Q_, cardiac_output, michaelis_menten

# 1. Plain numbers: use the documented canonical units.
cardiac_output(72, 70)                    # 72 min^-1 and 70 mL -> 5.04 L/min

# 2. Quantities: incompatible dimensions fail loudly.
cardiac_output(Q_(72, "1/min"), Q_(70, "mL"))          # 5.04 (L/min)
cardiac_output(72, 70, return_unit="mL/min")            # <Quantity(5040.0, 'milliliter / minute')>

v = michaelis_menten(
    Q_(2, "mmol/L"), Q_(10, "umol/min"), Q_(1, "mmol/L"),
    return_unit="nmol/s",
)
```

- A plain-number return is a `float` in the function's documented canonical/default unit. Passing `return_unit="..."` returns a Pint `Quantity` and converts/checks the unit.
- `Q_(value, "unit")` is a convenience alias for `pint.Quantity`. `ureg` is also exported if you prefer to construct quantities yourself.
- Incompatible dimensions raise `UnitMismatchError`; passing a quantity for only one member of a pair that must share units raises `UnitError`. Both derive from `ValueError`.
- The registry adds named dimensionless counting units useful in biology: `cells`, `CFU`, `copies`, `individuals`, and `organisms`. For example, `Q_(1e5, "cells/mL")` can be converted to `1/L` or `cells/m**3`.
- Temperature arguments that represent absolute temperature accept `degC` quantities and convert to kelvin. Q10's temperature arguments are absolute; delta-temperature units are rejected there.
- **Mass concentration is not magically converted to molar concentration.** Convert mg/mL to mol/L yourself using molecular weight before supplying concentration quantities. The package refuses a dimensionally incompatible value rather than guessing.

Most functions choose practical default units: enzyme velocity is µmol/min unless you give `vmax` a quantity, outputs that inherit an input's units (for example growth rate or Q10) preserve those units when a quantity is supplied and otherwise use a stated canonical unit. Read the `Parameters`/`Returns` section of any docstring with `help(bioformulas.function_name)`.

## Quick formula examples

```python
from bioformulas import (
    Q_, michaelis_menten, gibbs_free_energy, q10_temperature_response,
    specific_growth_rate, logistic_dose_response, photosynthesis_light_response,
    expected_heterozygosity, shannon_diversity, dna_concentration,
)

# Reversible inhibition: omit inhibitor for plain Michaelis-Menten kinetics.
michaelis_menten(
    2, 10, 1, inhibitor=1, inhibitor_type="competitive", ki=1,
)  # 5.0 umol/min when vmax is bare

# Thermodynamics; a quantity's units are converted to J/mol, K, J/(mol K).
gibbs_free_energy(Q_(-100, "kJ/mol"), Q_(26.85, "degC"), Q_(-0.2, "kJ/(mol*K)"))
# -40.0 (kJ/mol)

# Q10: 10 mg/(L day) at 20 C, Q10 = 2 -> 20 mg/(L day) at 30 C
q10_temperature_response(Q_(10, "mg/(L*day)"), 2.0, 30, 20, return_unit="mg/(L*h)")

# Growth between counts, with an optional lag phase.
specific_growth_rate(100, 800, Q_(3, "hour"))             # 0.6931... h^-1
specific_growth_rate(100, 800, Q_(3, "hour"), lag_time=Q_(1, "hour"))  # 1.0397... h^-1

# Inhibition curve (direction='decreasing'), fold change in dose changes response.
logistic_dose_response(Q_(2, "uM"), Q_(1, "uM"), direction="decreasing")

# Ecology: light response and diversity.
photosynthesis_light_response(
    Q_(1000, "umol/(m**2*s)"), Q_(20, "umol/(m**2*s)"), 0.05,
    dark_respiration=Q_(2, "umol/(m**2*s)"), model="hyperbolic",
)
shannon_diversity([10, 10], base="2", as_effective_number=True)  # 2.0
expected_heterozygosity([0.6, 0.4])                          # 0.48

# A260 estimate for dsDNA (default 50 ng/uL per A260 unit at 10 mm).
dna_concentration(1.0, dilution_factor=2)                       # 100 ng/uL
```

## `stats_summary`: from DataFrame to PDF

```python
stats_summary(
    data,
    output="stats_summary.pdf",       # must end in .pdf; parents are created
    columns=None,                     # default: all real numeric columns
    group_column=None,                # split rows into groups by this column
    pair_column=None,                 # subject ID for paired tests in long format
    comparisons=None,                 # None, "all", or label sequence(s)
    test="auto",                      # Welch t / ANOVA / paired t when paired=True
    paired=False,                     # paired=True only changes test="auto"
    alternative="two-sided",          # "two-sided", "less", or "greater"
    alpha=0.05,
    correction="holm",                # none, holm, bonferroni, fdr_bh, fdr_by
    units=None,                       # {column: "unit label"} for display only
    plot_types=("histogram", "boxplot", "correlation"),
    correlation_method="pearson",    # spearman or kendall also work
    title="Statistical Summary",
    author="bioformulas",
    overwrite=True,
    nonfinite="raise",                # or "drop": treat +inf/-inf as missing
    # also: bins, show_kde, max_groups_in_plot, max_heatmap_variables
)
```

`stats_summary` returns a `StatsReport` dataclass with:

| Attribute | Contents |
|---|---|
| `output_path` | Absolute `pathlib.Path` to the PDF |
| `summary` | One row per numeric outcome: n, missing, mean, median, SD, SEM, CI, min, Q1, Q3, max, CV% |
| `group_summary` | The same summaries by observed group when `group_column` is used, else `None` |
| `comparisons` | One row per requested test: groups, test, n, statistic, raw p, adjusted p, effect size, status, notes |
| `metadata` | Row/column/group counts, parameters, missing-value counts, PDF page count, and other run facts |

The input DataFrame is never modified. Boolean, datetime, text, and complex columns are excluded from default numeric outcomes; explicitly selecting a non-numeric column raises a helpful `TypeError`. NaN is allowed. Infinite values raise by default; with `nonfinite="drop"` they are treated as missing and the count is disclosed in the PDF.

### Choose comparisons

**Long format, one row per observation** — group levels are selected with `group_column`:

```python
report = stats_summary(
    long_df,
    group_column="treatment",
    comparisons=[("control", "drug"), ("control", "vehicle")],
    test="welch_t",                 # or mann_whitney for an independent rank test
    correction="fdr_bh",
    units={"response": "mV"},
)
```

Each requested pair is tested for every selected numeric outcome. For a three-plus group comparison use an omnibus test:

```python
stats_summary(
    long_df, group_column="treatment",
    comparisons=[("control", "drug", "vehicle")],
    test="anova",                   # welch_anova or kruskal are alternatives
)
```

**Wide format, one row per subject** — without `group_column`, labels are numeric column names:

```python
stats_summary(
    wide_df,                        # columns: control, low_dose, high_dose
    columns=["control", "low_dose", "high_dose"],
    comparisons=["control", "low_dose"],      # one pair
    test="auto", paired=True,                 # -> paired t-test; rows are matched
)

stats_summary(
    wide_df, columns=["control", "low_dose", "high_dose"],
    comparisons=["control", "low_dose", "high_dose"],
    test="kruskal",
)
```

With wide paired comparisons, rows must already be matched by subject; rows missing either member are dropped for that comparison and the number excluded is reported. In long format, paired tests **require `pair_column`** (for example, subject ID). The package then aligns values by subject within each group, excludes incomplete pairs, rejects duplicate subject/group rows, and notes how many pairs were excluded. Number of pairs is stored in `n_pairs`.

`comparisons="all"` means all pairwise combinations for two-group/auto tests, or one omnibus test across all levels/columns when an omnibus test is selected. `comparisons=None` produces a descriptive report with no p-values.

### Supported tests and customisation

| `test` | Use and key assumptions | Effect size in `comparisons` |
|---|---|---|
| `"auto"` | 2 groups: Welch t (or paired t with `paired=True`); 3+: one-way ANOVA. Paired auto also requires `paired=True`. | depends on resolved test |
| `"welch_t"` | Two independent means, no equal-variance assumption | Cohen's d (pooled SD) |
| `"student_t"` | Two independent means, equal population variances assumed | Cohen's d (pooled SD) |
| `"paired_t"` | Matched pairs; differences approximately normal | Cohen's d_z |
| `"mann_whitney"` | Two independent samples, rank-based | rank-biserial correlation |
| `"wilcoxon"` | Matched pairs, signed-rank test; zero differences ignored (`zero_method="wilcox"`) | matched-pairs rank-biserial correlation |
| `"anova"` | 3+ independent groups, equal variances and normal residuals assumed | eta squared |
| `"welch_anova"` | 3+ independent groups, no equal-variance assumption | eta squared |
| `"kruskal"` | 3+ independent groups, rank-based | epsilon squared |

Other controls:

- `alternative="less"` or `"greater"` changes the directional p-value for two-group tests. It is rejected when an omnibus test is requested. Group order (or wide column order) defines the direction: `"less"` asks whether the first tends to be smaller than the second.
- `correction` choices are `"holm"` (default), `"bonferroni"`, `"fdr_bh"` (Benjamini-Hochberg), `"fdr_by"` (Benjamini-Yekutieli), and `"none"`/`None`. Both raw `p_value` and adjusted `p_adjusted` are returned; `significant` means `p_adjusted < alpha` and a test was estimable.
- `alpha` sets the significance threshold and the mean confidence interval's complement. Intervals use the t distribution with n − 1 degrees of freedom and are not multiplicity-adjusted.
- `nonfinite` and missing values: NaN values are handled per analysis by deletion; no imputation is performed. Pairwise sample sizes are in each comparison row.
- Explicit methods take precedence; `paired` only affects `test="auto"`. Repeated-measures omnibus tests are not implemented: for paired data with three-plus conditions, request pairwise paired tests instead (with multiple-testing correction).
- Tests that cannot be estimated (for example both groups have zero variance, all paired differences are zero, or too few observations) appear with `status="not_estimable"`, a reason in `notes`, and NaN statistic/p-values. They are not silently dropped and are excluded from the correction family.

### What the PDF contains

1. **Report identity and dataset profile** — title, generation time, observations, outcomes, groups, missing values, duplicates, and tests estimable/requested.
2. **Descriptive statistics** — overall table with n, missing, mean, median, SD, SEM, CI, min, quartiles, max, CV%; grouped table when applicable. Units supplied with `units=` appear beside outcome names.
3. **Group comparisons** — estimable tests, statistic, raw p, adjusted p, effect-size label and value, status, and notes for exclusions or non-estimability.
4. **Visual profile** — density histograms (optionally overlaid by group and with Gaussian KDE), grouped/overall box plots with raw observations, and a Pearson/Spearman/Kendall correlation heatmap using pairwise complete observations.
5. **Methods and interpretation** — assumptions for only the tests used, effect-size definitions, correction, missing-data and unit caveats.

`units` is a presentation aid only. `stats_summary` will not convert DataFrame values between units or infer units from column names; convert all columns to a common unit before comparing them. Use `plot_types=()` for a text-and-table-only PDF. `max_groups_in_plot` limits groups displayed in charts (largest groups first), not groups analysed. `max_heatmap_variables` limits the heatmap only; all outcomes remain in tables and histograms/box plots. `bins` accepts a positive integer or NumPy bin-rule string. `show_kde` controls density overlays. `overwrite=False` protects an existing file; generation is atomic, so a failed report does not leave a half-written destination.

## Formula catalog

The table lists each function with its most important arguments and **plain-number default output unit**. Every function signature has additional optional controls and an `Any` annotation for unit-aware inputs; see the built-in docstring for full parameter units and assumptions.

### Biochemistry and general cell physiology

| Function | Arguments (key optional controls) | Default result |
|---|---|---|
| `nernst_equation` | `c_out, c_in`; `charge`, `temperature`, `orientation` | V |
| `goldman_hodgkin_katz_potential` | `p_na, p_k, p_cl`, six outside/inside concentrations; `temperature` | V |
| `henderson_hasselbalch` | `pka, conjugate_base, weak_acid`; `temperature`, `pka_temperature_coefficient` | pH (dimensionless) |
| `buffer_ratio` | `ph, pka` | base/acid ratio |
| `michaelis_menten` | `substrate, vmax, km`; `inhibitor`, `inhibitor_type`, `ki`, `ki_uncompetitive` | vmax's unit (µmol/min if bare) |
| `hill_equation` | `ligand, half_saturation_constant, hill_coefficient`; `minimum`, `maximum` | asymptote scale |
| `catalytic_efficiency` | `kcat, km` | L mol⁻¹ s⁻¹ |
| `enzyme_turnover_number` | `vmax, enzyme_concentration`; `binding_sites` | s⁻¹ |
| `gibbs_free_energy` | `delta_h, temperature, delta_s`; `reaction_quotient` | kJ/mol |
| `delta_g_from_equilibrium_constant` | `equilibrium_constant, temperature` | kJ/mol |
| `equilibrium_constant_from_delta_g` | `delta_g, temperature` | dimensionless |
| `arrhenius_equation` | `rate_constant_at_reference, reference_temperature, target_temperature, activation_energy` | same rate unit (s⁻¹ if bare) |
| `osmotic_pressure` | `solute_concentration`; `temperature`, `van_t_hoff_factor` | Pa |
| `fick_first_law` | `diffusion_coefficient, concentration_difference, distance`; `area`, `return_unit` | mol m⁻² s⁻¹ (mol/s with area) |
| `poiseuille_flow` | `pressure_difference, radius, viscosity, length` | m³/s |
| `q10_temperature_response` | `rate_at_reference, q10, temperature, reference_temperature`; `temperature_unit` | rate's unit (day⁻¹ if bare) |

### Molecular biology, growth, and genetics

| Function | Arguments (key optional controls) | Default result |
|---|---|---|
| `dna_concentration` | `absorbance_260`; `extinction_coefficient`, `path_length`, `dilution_factor`, `blank_absorbance` | ng/µL |
| `gc_content` | `sequence`; `include_ambiguous`, `return_unit` | fraction (use `"percent"` for %) |
| `dilution_volume` | `stock_concentration, working_concentration, final_volume` | mL |
| `pcr_cycles_required` | `initial_copies, target_copies`; `efficiency`, `rounding` | integer cycles |
| `specific_growth_rate` | `initial_count, final_count, elapsed_time`; `lag_time`, `time_unit` | 1/time_unit |
| `doubling_time` | `initial_count, final_count, elapsed_time`; `lag_time`, `time_unit` | time_unit |
| `exponential_growth` | `initial_count, growth_rate, time`; `time_unit` | abundance in initial_count's unit |
| `logistic_growth` | `initial_count, growth_rate, time, carrying_capacity`; `time_unit` | abundance in initial_count's unit |
| `hardy_weinberg` | `allele_frequency`; `as_percent` | dict AA/Aa/aa fractions |
| `allele_frequency` | `homozygous_dominant, heterozygous, homozygous_recessive`; `allele`, `as_percent` | fraction |
| `expected_heterozygosity` | `allele_frequencies`; `sample_size`, `unbiased`, `as_percent` | fraction |

### Ecology and evolution

| Function | Arguments (key optional controls) | Default result |
|---|---|---|
| `mark_recapture_estimate` | `marked_first, total_second, marked_recaptured`; `method` = Chapman/Lincoln-Petersen | estimated population size |
| `shannon_diversity` | `counts`; `base`, `as_effective_number` | entropy in chosen base |
| `simpson_diversity` | `counts`; `index` = gini_simpson/dominance/inverse_simpson (`simpson_d` aliases dominance), `finite_sample` | requested Simpson index |
| `pielou_evenness` | `counts`; `base` | 0–1 evenness |
| `species_richness` | `counts`; `threshold` | integer species count |
| `margalef_richness` | `counts`; `log_base` | Margalef index |
| `bray_curtis_dissimilarity` | `site_a, site_b`; `similarity` | 0–1 dissimilarity |
| `jaccard_similarity` | `site_a, site_b`; `quantitative`, `distance` | 0–1 similarity |
| `photosynthesis_light_response` | `irradiance, maximum_rate, initial_slope`; `dark_respiration`, `model` | µmol CO₂ m⁻² s⁻¹ |
| `holling_functional_response` | `prey_density, attack_rate, handling_time`; `hill_exponent` | day⁻¹ per predator |
| `species_area_relationship` | `area, coefficient, exponent`; `area_unit` | predicted species |
| `trophic_transfer_efficiency` | `production_next_level, production_previous_level`; `as_percent` | fraction |

### Human/mammalian physiology and pharmacology

| Function | Arguments (key optional controls) | Default result |
|---|---|---|
| `cardiac_output` | `heart_rate, stroke_volume` | L/min |
| `mean_arterial_pressure` | `systolic_pressure, diastolic_pressure`; `systolic_weight` | mmHg |
| `alveolar_gas_equation` | `fio2`; `atmospheric_pressure`, `arterial_co2`, `water_vapor_pressure`, `respiratory_quotient` | mmHg |
| `logistic_dose_response` | `concentration, ec50, hill_slope`; `bottom`, `top`, `direction` | asymptote scale |
| `first_order_decay` | `initial_amount, elimination_rate_constant, elapsed_time`; `time_unit` | initial_amount's unit |
| `half_life_from_rate_constant` | `elimination_rate_constant`; `time_unit` | time_unit (hour if bare) |

See [docs/formulas.md](docs/formulas.md) for equations, options, and modelling assumptions in one place.

## Scientific scope and caveats

These are scalar, deterministic, textbook-level models intended for education, exploratory analysis, and reproducible calculation. They do not fit models to data, propagate measurement uncertainty, or validate study design. Important limits are documented next to each function:

- Nernst/GHK assume ideal concentrations/activities, constant fields, and specified permeant ions. GHK is a steady-state potential, not a single-ion equilibrium potential.
- Michaelis-Menten inhibition models assume rapid equilibrium and the stated pure inhibition mechanism. Uncompetitive inhibition makes both apparent Vmax and apparent Km smaller; Ki inputs are dissociation constants.
- `dna_concentration` is an optical estimate dependent on the chosen extinction coefficient and instrument linearity.
- Mark-recapture estimators assume a closed, well-mixed population and equal catchability. Zero recaptures are rejected.
- Diversity indices depend on sampling effort and scale. Margalef's default uses the natural logarithm; pass `log_base` to change it.
- `logistic_dose_response`: both plain-number 0–100 and 0–1 scales are valid ways to pass `bottom`/`top`. Units attach to the asymptotes you supply, so `bottom=0, top=1, return_unit="%"` gives 50%, while `bottom=Q_(0,"%"), top=Q_(100,"%")` also gives 50%. With plain 0 and 100 there is no automatic percent unit. Read the docstring before mixing units and response scales.
- `holling_functional_response` with `hill_exponent=1` is Holling Type II; values above 1 give a sigmoidal Type III-like curve and change the dimensions of `attack_rate` (canonical m^(2n) day⁻¹). Quantities let the package check those units for you.
- Alveolar gas and mean arterial pressure equations are educational estimates, not clinical decision tools.

If a parameter is outside its mathematical domain (negative concentration, zero denominator, unknown group label, incompatible unit, missing comparison labels, insufficient observations for a test), the package raises a specific exception or records a non-estimable comparison rather than fabricating a value.

## Development and verification

```bash
python -m pip install -e ".[dev]"
python -m pytest
python -m build
python -m twine check dist/*
```

The test suite covers every formula, unit conversion and rejection, group/paired/omnibus tests against SciPy reference values, multiplicity adjustments, validation errors, PDF text/content, embedded figures, overwrite protection, and missing/non-finite data. PDF tests use pytest's `tmp_path`. On this Windows workspace, run the test process with temporary-file access if the agent sandbox blocks its own temporary folders.

Project layout:

```text
src/bioformulas/
  fundamentals.py  chemistry, thermodynamics, enzyme kinetics, transport
  molecular.py     DNA/RNA, dilution, growth, population genetics
  ecology.py       diversity, mark-recapture, functional responses, ecosystems
  physiology.py    cardiovascular, respiratory, pharmacology
  units.py         Pint registry and conversion helpers
  stats.py         DataFrame validation, statistics, effect sizes, report model
  _report.py       ReportLab layout and Matplotlib figures
  __init__.py      public imports and FORMULA_FUNCTIONS
examples/          runnable formula tour and complete report example
tests/             57 pytest tests
docs/              formula reference
```

## License

MIT. See [LICENSE](LICENSE).
