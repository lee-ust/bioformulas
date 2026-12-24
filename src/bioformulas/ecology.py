"""Population, community, and ecosystem ecology equations."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .units import (
    Quantity,
    UnitMismatchError,
    _as_magnitude,
    _count,
    _diversity_base,
    _finish,
    _ratio,
    _real,
    _source_magnitude,
    _vector,
    ureg,
)

__all__ = [
    "mark_recapture_estimate",
    "shannon_diversity",
    "simpson_diversity",
    "pielou_evenness",
    "species_richness",
    "margalef_richness",
    "bray_curtis_dissimilarity",
    "jaccard_similarity",
    "photosynthesis_light_response",
    "holling_functional_response",
    "species_area_relationship",
    "trophic_transfer_efficiency",
]


def mark_recapture_estimate(
    marked_first: int,
    total_second: int,
    marked_recaptured: int,
    *,
    method: str = "chapman",
) -> float:
    """Estimate closed-population size from a mark-recapture experiment.

    Parameters
    ----------
    marked_first:
        Number of individuals marked and released in the first sample, > 0.
    total_second:
        Total individuals examined in the second sample, > 0.
    marked_recaptured:
        Marked individuals found in the second sample, > 0 and no greater than
        either sample size.
    method:
        ``"chapman"`` (default) uses the less-biased modified Lincoln-Petersen
        estimator ``N = (M + 1)(C + 1)/(R + 1) - 1``.
        ``"lincoln_petersen"`` uses ``N = M * C / R``.

    Returns
    -------
    float
        Estimated population size at the time of sampling. Zero recaptures are
        rejected because the simple estimator is then undefined or infinite.

    Notes
    -----
    Assumes a closed population (no births, deaths, immigration, or emigration
    between samples), marks are not lost, marked animals mix randomly, and all
    animals are equally likely to be captured. Chapman's estimator is generally
    preferred for small samples. Neither estimate is suitable when recapture
    probability depends on marked status (trap response).
    """
    if method not in {"chapman", "lincoln_petersen"}:
        raise ValueError("method must be 'chapman' or 'lincoln_petersen'.")
    m = _count(marked_first, "marked_first")
    c = _count(total_second, "total_second")
    r = _count(marked_recaptured, "marked_recaptured")
    if m <= 0 or c <= 0 or r <= 0:
        raise ValueError("marked_first, total_second, and marked_recaptured must all be positive.")
    if r > m or r > c:
        raise ValueError("marked_recaptured cannot exceed marked_first or total_second.")
    if method == "lincoln_petersen":
        return m * c / r
    return (m + 1.0) * (c + 1.0) / (r + 1.0) - 1.0


def _relative_abundances(counts: Any) -> np.ndarray:
    """Validate community counts and return positive relative abundances."""
    abundances = _vector(counts, "counts")
    total = float(np.sum(abundances))
    if total <= 0:
        raise ValueError("counts must contain at least one positive abundance.")
    return abundances / total


def _shannon_from_abundances(abundances: np.ndarray, base: float) -> float:
    positive = abundances[abundances > 0]
    return float(-np.sum(positive * np.log(positive) / math.log(base)))


def shannon_diversity(
    counts: Sequence[float],
    *,
    base: str | float = "e",
    as_effective_number: bool = False,
) -> float:
    """Calculate Shannon entropy / diversity of a community.

    ``H = -sum(p_i * log_b(p_i))`` with ``p_i = counts_i / sum(counts)``.

    Parameters
    ----------
    counts:
        One-dimensional sequence of non-negative abundances (counts, biomass,
        or coverage). Zero-abundance species contribute nothing. Values may be
        raw counts or already-normalised relative abundances; they are always
        converted to proportions by dividing by their total.
    base:
        Logarithm base: ``"e"`` (default), ``"2"``, ``"10"``, or a number
        greater than 0 and not equal to 1. Comparisons of diversity must use
        the same base.
    as_effective_number:
        If True, return the effective number of species ``base ** H`` (Hill
        number of order 1), which is exp(H) for natural-log diversity.

    Returns
    -------
    float
        Shannon diversity in the chosen log base, or its effective number of
        equally common species when ``as_effective_number=True``.

    Notes
    -----
    Shannon diversity weights rare species more than Simpson dominance. It is
    sensitive to sampling effort and includes no evolutionary or functional
    information. Compare samples only when sampling methods and effort are
    reasonably comparable.
    """
    b = _diversity_base(base)
    h = _shannon_from_abundances(_relative_abundances(counts), b)
    return float(b**h) if as_effective_number else h


def simpson_diversity(
    counts: Sequence[float],
    *,
    index: str = "gini_simpson",
    finite_sample: bool = False,
) -> float:
    """Calculate Simpson dominance, Gini-Simpson diversity, or inverse Simpson.

    Parameters
    ----------
    counts:
        One-dimensional sequence of non-negative abundances (counts, biomass,
        or coverage) containing at least one positive value.
    index:
        ``"gini_simpson"`` (default) returns ``1 - sum(p_i^2)``, the standard
        Gini-Simpson diversity index (higher means more diverse).
        ``"dominance"`` (also accepted as ``"simpson_d"``) returns
        ``sum(p_i^2)``, Simpson's dominance index (lower means more diverse).
        ``"inverse_simpson"`` returns ``1 / sum(p_i^2)``, an effective number
        of species.
    finite_sample:
        If True, use the nearly unbiased finite-sample dominance
        ``sum(n_i(n_i - 1)) / (N(N - 1))`` on whole-number counts with N >= 2.
        For ``"dominance"``/``"simpson_d"`` this is the unbiased probability
        that two randomly drawn individuals belong to the same species;
        ``"gini_simpson"`` returns one minus that probability. This correction
        is unavailable for ``"inverse_simpson"`` because no equally simple
        unbiased reciprocal estimator exists.

    Returns
    -------
    float
        Requested Simpson index.

    Notes
    -----
    Values are computed from relative abundances and are dominated by common
    species. The finite-sample correction addresses small-sample bias in the
    dominance estimator; it is not a substitute for adequate sampling.
    """
    allowed = {"gini_simpson", "dominance", "simpson_d", "inverse_simpson"}
    if index not in allowed:
        raise ValueError(f"index must be one of {sorted(allowed)}.")
    abundances = _vector(counts, "counts")
    total = float(np.sum(abundances))
    if total <= 0:
        raise ValueError("counts must contain at least one positive abundance.")
    if finite_sample:
        if index == "inverse_simpson":
            raise ValueError("finite_sample correction is not supported for inverse_simpson.")
        if not np.allclose(abundances, np.round(abundances), rtol=0.0, atol=1e-9):
            raise ValueError("finite_sample=True requires whole-number counts.")
        if total < 2:
            raise ValueError("finite_sample=True requires at least two individuals in total.")
        dominance = float(np.sum(abundances * (abundances - 1.0)) / (total * (total - 1.0)))
    else:
        dominance = float(np.sum((abundances / total) ** 2))
    if index in {"dominance", "simpson_d"}:
        return dominance
    if index == "gini_simpson":
        return 1.0 - dominance
    if dominance <= 0:
        raise ValueError("inverse_simpson is undefined when Simpson dominance is zero.")
    return 1.0 / dominance


def pielou_evenness(
    counts: Sequence[float],
    *,
    base: str | float = "e",
) -> float:
    """Calculate Pielou's evenness from community abundances.

    ``J = H / log_b(S)``, where H is Shannon diversity and S is the number of
    observed species (positive abundances).

    Parameters
    ----------
    counts:
        One-dimensional sequence of non-negative abundances with a positive
        total.
    base:
        Log base for Shannon entropy and ``log_b(S)``: ``"e"`` (default),
        ``"2"``, ``"10"``, or a positive number not equal to 1. The resulting
        evenness does not depend on the chosen base.

    Returns
    -------
    float
        Evenness between 0 and 1. A one-species community returns 1.0 by
        convention because it has no inequality among species.

    Notes
    -----
    Pielou's J is sensitive to species richness and sampling effort; it should
    be interpreted alongside richness and diversity rather than alone.
    """
    b = _diversity_base(base)
    abundances = _relative_abundances(counts)
    species = int(np.count_nonzero(abundances > 0))
    if species == 1:
        return 1.0
    h = _shannon_from_abundances(abundances, b)
    return float(min(1.0, max(0.0, h / (math.log(species) / math.log(b)))))


def species_richness(
    counts: Sequence[float],
    *,
    threshold: float = 0.0,
) -> int:
    """Count species whose abundance is greater than a threshold.

    Parameters
    ----------
    counts:
        One-dimensional sequence of non-negative abundances.
    threshold:
        Non-negative abundance threshold. Species with ``count > threshold``
        are counted (default 0, so every detected species counts).

    Returns
    -------
    int
        Observed species richness at the chosen threshold.

    Notes
    -----
    This is unrarefied richness, so it depends strongly on sample area/effort.
    Use rarefaction or richness estimators for comparisons when sampling effort
    differs; those methods are not part of this function.
    """
    abundances = _vector(counts, "counts")
    cutoff = _real(threshold, "threshold")
    if cutoff < 0:
        raise ValueError("threshold must not be negative.")
    return int(np.count_nonzero(abundances > cutoff))


def margalef_richness(
    counts: Sequence[float],
    *,
    log_base: str | float = "e",
) -> float:
    """Calculate Margalef's species richness index.

    ``d = (S - 1) / log_b(N)``, where S is observed richness, N is total
    abundance, and b is the log base (natural log by default).

    Parameters
    ----------
    counts:
        One-dimensional sequence of non-negative abundances with total N > 1.
    log_base:
        Logarithm base: ``"e"`` (default), ``"2"``, ``"10"``, or a positive
        number not equal to 1. The default follows Margalef's usual natural-log
        definition. For another base b, the index is multiplied by ln(b)
        relative to the natural-log version (equivalently, it is inversely
        proportional to log_b N).

    Returns
    -------
    float
        Margalef's index. It increases with species richness but depends on
        total abundance and sampling effort.
    """
    b = _diversity_base(log_base)
    abundances = _vector(counts, "counts")
    total = float(np.sum(abundances))
    if total <= 1:
        raise ValueError("Total abundance must be greater than 1 to calculate Margalef richness.")
    species = int(np.count_nonzero(abundances > 0))
    return (species - 1.0) / (math.log(total) / math.log(b))


def bray_curtis_dissimilarity(
    site_a: Sequence[float],
    site_b: Sequence[float],
    *,
    similarity: bool = False,
) -> float:
    """Calculate Bray-Curtis dissimilarity or similarity between two communities.

    ``BC = sum(|a_i - b_i|) / sum(a_i + b_i)``.

    Parameters
    ----------
    site_a, site_b:
        Equal-length one-dimensional sequences of non-negative abundances for
        the same set of species. They may be raw counts or standardised
        abundances. The combined total must be positive.
    similarity:
        If False (default), return dissimilarity ``BC`` from 0 (identical) to
        1 (no shared abundance). If True, return ``1 - BC``.

    Returns
    -------
    float
        Bray-Curtis dissimilarity or similarity. The index is abundance-based
        and does not count shared absences as similarity.
    """
    a = _vector(site_a, "site_a")
    b = _vector(site_b, "site_b")
    if a.shape != b.shape:
        raise ValueError("site_a and site_b must contain the same number of species.")
    combined = float(np.sum(a + b))
    if combined <= 0:
        raise ValueError("site_a and site_b cannot both be all zero.")
    dissimilarity = float(np.sum(np.abs(a - b)) / combined)
    dissimilarity = min(1.0, max(0.0, dissimilarity))
    return 1.0 - dissimilarity if similarity else dissimilarity


def jaccard_similarity(
    site_a: Sequence[float],
    site_b: Sequence[float],
    *,
    quantitative: bool = False,
    distance: bool = False,
) -> float:
    """Calculate Jaccard similarity or distance between two communities.

    Parameters
    ----------
    site_a, site_b:
        Equal-length one-dimensional sequences of non-negative abundances for
        the same set of species. At least one species must be present across
        the two sites.
    quantitative:
        If False (default), use presence/absence: Jaccard similarity is
        ``shared / (shared + unique_to_a + unique_to_b)``, equivalently
        ``c / (a + b - c)``. If True, use the abundance-weighted analogue
        ``sum(min(a_i, b_i)) / sum(max(a_i, b_i))`` (also called the Ruzicka
        or quantitative Jaccard similarity).
    distance:
        If True, return ``1 - similarity``; otherwise return similarity.

    Returns
    -------
    float
        Jaccard similarity or Jaccard distance, between 0 and 1. The binary
        version ignores abundance and treats shared absences as uninformative.
    """
    a = _vector(site_a, "site_a")
    b = _vector(site_b, "site_b")
    if a.shape != b.shape:
        raise ValueError("site_a and site_b must contain the same number of species.")
    if quantitative:
        denominator = float(np.sum(np.maximum(a, b)))
        if denominator <= 0:
            raise ValueError("At least one species must have positive abundance.")
        similarity = float(np.sum(np.minimum(a, b)) / denominator)
    else:
        present_a = a > 0
        present_b = b > 0
        union = int(np.count_nonzero(present_a | present_b))
        if union == 0:
            raise ValueError("At least one species must be present at one of the sites.")
        similarity = float(np.count_nonzero(present_a & present_b) / union)
    similarity = min(1.0, max(0.0, similarity))
    return 1.0 - similarity if distance else similarity


def photosynthesis_light_response(
    irradiance: Any,
    maximum_rate: Any,
    initial_slope: Any,
    *,
    dark_respiration: Any = 0.0,
    model: str = "hyperbolic",
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate gross or net photosynthesis along a light-response curve.

    Parameters
    ----------
    irradiance:
        Photosynthetically active irradiance in µmol photons m^-2 s^-1 (or a
        compatible quantity), >= 0.
    maximum_rate:
        Light-saturated gross photosynthetic rate Pmax in µmol CO2 m^-2 s^-1
        (or compatible quantity), > 0.
    initial_slope:
        Initial light-limited slope alpha, dimensionless (mol CO2 per mol
        photons), >= 0. Units cancel because irradiance and Pmax share the same
        molar area-time unit.
    dark_respiration:
        Positive magnitude of respiration in the same rate unit as maximum_rate;
        it is subtracted to produce net photosynthesis. Default 0 (gross).
    model:
        ``"hyperbolic"`` (default): ``Pg = Pmax * (alpha I) / (Pmax + alpha I)``.
        ``"exponential"``: ``Pg = Pmax * (1 - exp(-alpha I / Pmax))``. Both
        approach Pmax as irradiance increases; their shapes at intermediate
        light differ somewhat.
    return_unit:
        Optional rate unit such as ``"mol/(m**2*h)"``; otherwise a float in
        µmol m^-2 s^-1 is returned.

    Returns
    -------
    float or pint.Quantity
        Net photosynthetic rate in µmol CO2 m^-2 s^-1 by default. It can be
        negative when dark respiration exceeds gross photosynthesis.

    Notes
    -----
    These are empirical light-response curves without photoinhibition. Pmax
    and the initial slope are fitted parameters, and dark respiration is often
    treated as constant over the measurement period.
    """
    if model not in {"hyperbolic", "exponential"}:
        raise ValueError("model must be 'hyperbolic' or 'exponential'.")
    rate_unit = "umol/(m**2*s)"
    i = _as_magnitude(irradiance, rate_unit, "irradiance")
    pmax = _as_magnitude(maximum_rate, rate_unit, "maximum_rate")
    alpha = _as_magnitude(initial_slope, "dimensionless", "initial_slope")
    respiration = _as_magnitude(dark_respiration, rate_unit, "dark_respiration")
    if i < 0:
        raise ValueError("irradiance must not be negative.")
    if pmax <= 0:
        raise ValueError("maximum_rate must be greater than zero.")
    if alpha < 0:
        raise ValueError("initial_slope must not be negative.")
    if respiration < 0:
        raise ValueError("dark_respiration must not be negative.")
    light_saturation_ratio = alpha * i / pmax
    if model == "hyperbolic":
        gross = pmax * light_saturation_ratio / (1.0 + light_saturation_ratio)
    else:
        gross = pmax * -math.expm1(-light_saturation_ratio)
    return _finish(gross - respiration, rate_unit, return_unit)


def holling_functional_response(
    prey_density: Any,
    attack_rate: Any,
    handling_time: Any,
    *,
    hill_exponent: float = 1.0,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate a Holling functional response, including sigmoidal Type III.

    ``f(N) = a N^n / (1 + a h N^n)``.

    Parameters
    ----------
    prey_density:
        Prey density N in individuals m^-2 (or a compatible quantity), >= 0.
    attack_rate:
        Attack coefficient a. Its units depend on ``hill_exponent``: for n = 1,
        m^2 day^-1; for general n, m^(2n) day^-1. Pass a quantity with those
        units for automatic conversion; bare numbers are interpreted in those
        canonical units.
    handling_time:
        Handling time h per captured prey in days (or compatible quantity), >= 0.
    hill_exponent:
        Shape exponent n, > 0. The default 1 gives Holling Type II; n > 1
        (commonly 2) gives a sigmoid Type III response. This is not the Hill
        coefficient of equilibrium binding.
    return_unit:
        Optional feeding-rate unit such as ``"1/hour"`` (converted from the
        canonical day^-1); otherwise a float in day^-1 per predator is returned.

    Returns
    -------
    float or pint.Quantity
        Per-predator feeding rate in prey per predator per day by default.

    Notes
    -----
    Assumes a homogeneous environment, constant attack and handling parameters,
    no predator interference, and no prey depletion during the measurement.
    For n=1 the maximum feeding rate is 1/h and the half-saturation density is
    1/(a h). With n > 1 the attack coefficient has different dimensions.
    """
    n = _real(hill_exponent, "hill_exponent")
    if n <= 0:
        raise ValueError("hill_exponent must be greater than zero.")
    prey = _as_magnitude(prey_density, "1/m**2", "prey_density")
    handling = _as_magnitude(handling_time, "day", "handling_time")
    try:
        canonical_attack_unit = (1.0 / ureg.Unit("day")) / (ureg.Unit("1/m**2") ** n)
    except Exception as exc:  # pragma: no cover - defensive for unusual pint versions
        raise ValueError("Could not construct attack_rate units for this hill_exponent.") from exc
    attack = _as_magnitude(attack_rate, canonical_attack_unit, "attack_rate")
    if prey < 0:
        raise ValueError("prey_density must not be negative.")
    if attack < 0:
        raise ValueError("attack_rate must not be negative.")
    if handling < 0:
        raise ValueError("handling_time must not be negative.")
    capture_pressure = attack * prey**n
    feeding_rate = capture_pressure / (1.0 + handling * capture_pressure)
    return _finish(feeding_rate, "1/day", return_unit)


def species_area_relationship(
    area: Any,
    coefficient: Any,
    exponent: float,
    *,
    area_unit: str = "m**2",
) -> float:
    """Predict species richness from area with a power-law species-area curve.

    ``S = c * A^z``, usually log-transformed as ``log(S) = log(c) + z log(A)``.

    Parameters
    ----------
    area:
        Habitat area in ``area_unit`` if bare, or any compatible area quantity.
        Must be > 0.
    coefficient:
        Positive multiplier c, in species per (area_unit)^z. Its numerical
        value and the fitted z depend on the area unit; keep them consistent
        with ``area_unit``.
    exponent:
        Positive scaling exponent z (typically about 0.15-0.35 for islands and
        habitat fragments). Must be > 0.
    area_unit:
        Area unit in which bare area and the coefficient are expressed;
        default m^2. A quantity for area is converted to this unit.

    Returns
    -------
    float
        Predicted number of species. This continuous prediction is not rounded
        to an integer.

    Notes
    -----
    The power law is an empirical approximation, not a mechanism. c and z are
    not universal and depend on taxon, habitat, sampling, and area range; do
    not extrapolate far beyond the fitted range.
    """
    if not isinstance(area_unit, str) or not area_unit.strip():
        raise UnitMismatchError("area_unit must be a non-empty area unit such as 'm**2' or 'ha'.")
    area_unit = area_unit.strip()
    try:
        valid_area_unit = ureg.Unit(area_unit).dimensionality == (ureg.meter**2).dimensionality
    except Exception as exc:
        raise UnitMismatchError(f"area_unit={area_unit!r} is not a recognized area unit.") from exc
    if not valid_area_unit:
        raise UnitMismatchError(f"area_unit={area_unit!r} must have dimensions of area.")
    area_value = _as_magnitude(area, area_unit, "area")
    c = _real(coefficient, "coefficient")
    z = _real(exponent, "exponent")
    if area_value <= 0:
        raise ValueError("area must be greater than zero.")
    if c <= 0:
        raise ValueError("coefficient must be greater than zero.")
    if z <= 0:
        raise ValueError("exponent must be greater than zero.")
    try:
        result = c * area_value**z
    except OverflowError as exc:
        raise ValueError("The predicted species richness is too large to represent.") from exc
    return _finish(result, "dimensionless")  # documented as a plain float


def trophic_transfer_efficiency(
    production_next_level: Any,
    production_previous_level: Any,
    *,
    as_percent: bool = False,
) -> float:
    """Calculate trophic transfer efficiency between adjacent trophic levels.

    ``efficiency = production_next_level / production_previous_level``.

    Parameters
    ----------
    production_next_level:
        Non-negative production (energy or biomass flux) of the consumer level.
    production_previous_level:
        Positive production of the resource level, in the same unit/dimension
        as production_next_level, for example both as J m^-2 year^-1 or both as
        g C m^-2 year^-1. Pass compatible quantities for both, or bare numbers
        for both.
    as_percent:
        If True, return a percentage (ratio * 100) rather than a proportion.

    Returns
    -------
    float
        Ratio of next-level to previous-level production, or its percentage.
        A value above 1 would exceed thermodynamic constraints and should
        prompt a check of units, time bases, and production accounting.
    """
    previous, _ = _source_magnitude(production_previous_level, "1", "production_previous_level")
    if previous <= 0:
        raise ValueError("production_previous_level must be greater than zero.")
    ratio = _ratio(
        production_next_level,
        production_previous_level,
        "production_next_level",
        "production_previous_level",
    )
    if ratio < 0:
        raise ValueError("production_next_level must not be negative.")
    return ratio * 100.0 if as_percent else ratio
