"""Unit-aware formulas for biology, biochemistry, ecology, and physiology.

The package exposes focused, documented scalar functions rather than a
domain-specific class hierarchy. Most functions accept either plain numbers in
their documented canonical unit or ``pint.Quantity`` objects, and every formula
that returns a physical quantity supports an optional ``return_unit``.

Examples
--------
>>> from bioformulas import nernst_equation, Q_
>>> round(nernst_equation(Q_(140, "mmol/L"), Q_(5, "mmol/L")), 4)
0.0891
>>> stats_summary(df, comparisons=["control", "treated"], output="report.pdf")  # doctest: +SKIP
"""

from ._version import __version__
from .ecology import (
    bray_curtis_dissimilarity,
    holling_functional_response,
    jaccard_similarity,
    margalef_richness,
    mark_recapture_estimate,
    photosynthesis_light_response,
    pielou_evenness,
    shannon_diversity,
    simpson_diversity,
    species_area_relationship,
    species_richness,
    trophic_transfer_efficiency,
)
from .fundamentals import (
    arrhenius_equation,
    buffer_ratio,
    catalytic_efficiency,
    delta_g_from_equilibrium_constant,
    enzyme_turnover_number,
    equilibrium_constant_from_delta_g,
    fick_first_law,
    gibbs_free_energy,
    goldman_hodgkin_katz_potential,
    henderson_hasselbalch,
    hill_equation,
    michaelis_menten,
    nernst_equation,
    osmotic_pressure,
    poiseuille_flow,
    q10_temperature_response,
)
from .molecular import (
    allele_frequency,
    dilution_volume,
    dna_concentration,
    doubling_time,
    expected_heterozygosity,
    exponential_growth,
    gc_content,
    hardy_weinberg,
    logistic_growth,
    pcr_cycles_required,
    specific_growth_rate,
)
from .physiology import (
    alveolar_gas_equation,
    cardiac_output,
    first_order_decay,
    half_life_from_rate_constant,
    logistic_dose_response,
    mean_arterial_pressure,
)
from .stats import StatsReport, stats_summary
from .units import Quantity, UnitError, UnitMismatchError, ureg

Q_ = Quantity
"""Convenience alias for creating a ``pint.Quantity``.

Examples: ``Q_(25, "degC")``, ``Q_(140, "mmol/L")``, and
``Q_(10, "umol/(L*min)")``.
"""

FORMULA_FUNCTIONS = (
    nernst_equation,
    goldman_hodgkin_katz_potential,
    henderson_hasselbalch,
    buffer_ratio,
    michaelis_menten,
    hill_equation,
    catalytic_efficiency,
    enzyme_turnover_number,
    gibbs_free_energy,
    delta_g_from_equilibrium_constant,
    equilibrium_constant_from_delta_g,
    arrhenius_equation,
    osmotic_pressure,
    fick_first_law,
    poiseuille_flow,
    q10_temperature_response,
    dna_concentration,
    gc_content,
    dilution_volume,
    pcr_cycles_required,
    specific_growth_rate,
    doubling_time,
    exponential_growth,
    logistic_growth,
    hardy_weinberg,
    allele_frequency,
    expected_heterozygosity,
    mark_recapture_estimate,
    shannon_diversity,
    simpson_diversity,
    pielou_evenness,
    species_richness,
    margalef_richness,
    bray_curtis_dissimilarity,
    jaccard_similarity,
    photosynthesis_light_response,
    holling_functional_response,
    species_area_relationship,
    trophic_transfer_efficiency,
    cardiac_output,
    mean_arterial_pressure,
    alveolar_gas_equation,
    logistic_dose_response,
    first_order_decay,
    half_life_from_rate_constant,
)
"""All 45 scalar equation functions, in documentation/catalog order."""

__all__ = [
    "__version__",
    "Q_",
    "Quantity",
    "UnitError",
    "UnitMismatchError",
    "ureg",
    "StatsReport",
    "stats_summary",
    "FORMULA_FUNCTIONS",
    *(function.__name__ for function in FORMULA_FUNCTIONS),
]
