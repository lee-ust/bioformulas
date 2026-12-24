"""Molecular biology, microbiology, and population-genetics calculations."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from .units import (
    Quantity,
    _as_magnitude,
    _count,
    _finish,
    _ratio,
    _reciprocal_unit,
    _real,
    _source_magnitude,
    _time_unit,
    _vector,
)

__all__ = [
    "dna_concentration",
    "gc_content",
    "dilution_volume",
    "pcr_cycles_required",
    "specific_growth_rate",
    "doubling_time",
    "exponential_growth",
    "logistic_growth",
    "hardy_weinberg",
    "allele_frequency",
    "expected_heterozygosity",
]


def dna_concentration(
    absorbance_260: Any,
    *,
    extinction_coefficient: Any = 50.0,
    path_length: Any = 10.0,
    dilution_factor: float = 1.0,
    blank_absorbance: float = 0.0,
    return_unit: str | None = None,
) -> float | Quantity:
    """Estimate nucleic-acid concentration from A260 absorbance.

    ``c = (A260 - blank) * dilution_factor * extinction_coefficient / (path_length / 10 mm)``.

    Parameters
    ----------
    absorbance_260:
        Absorbance at 260 nm, dimensionless (a ``pint.Quantity`` is accepted).
    extinction_coefficient:
        Concentration equivalent of one A260 unit at a 10 mm path, in ng/µL.
        The default 50 ng/µL is the common approximation for double-stranded
        DNA. Use 33 for single-stranded DNA and 40 for RNA as starting values,
        or a sequence-specific coefficient when available.
    path_length:
        Cuvette path length in mm, > 0 (default 10 mm). A nanodrop path such as
        0.1 mm is accepted as a quantity or as this bare number.
    dilution_factor:
        Fold dilution of the measured sample relative to the stock, > 0.
        Default 1 (undiluted).
    blank_absorbance:
        Blank A260 subtracted before calculation. Default 0.
    return_unit:
        Optional concentration unit for a returned quantity, for example
        ``"ug/mL"``; otherwise a float in ng/µL is returned.

    Returns
    -------
    float or pint.Quantity
        Estimated nucleic-acid concentration in ng/µL by default.

    Notes
    -----
    This is an optical estimate, not a purity assessment. Absorbance should be
    in the linear range of the instrument; contaminants, secondary structure,
    and the chosen extinction coefficient affect accuracy. Negative corrected
    absorbance is rejected.
    """
    a260 = _as_magnitude(absorbance_260, "dimensionless", "absorbance_260")
    blank = _as_magnitude(blank_absorbance, "dimensionless", "blank_absorbance")
    coefficient = _as_magnitude(extinction_coefficient, "ng/uL", "extinction_coefficient")
    path_mm = _as_magnitude(path_length, "mm", "path_length")
    dilution = _as_magnitude(dilution_factor, "dimensionless", "dilution_factor")
    if coefficient <= 0:
        raise ValueError("extinction_coefficient must be greater than zero.")
    if path_mm <= 0:
        raise ValueError("path_length must be greater than zero.")
    if dilution <= 0:
        raise ValueError("dilution_factor must be greater than zero.")
    corrected = a260 - blank
    if corrected < 0:
        raise ValueError("Blank-corrected absorbance_260 must not be negative.")
    concentration = corrected * dilution * coefficient / (path_mm / 10.0)
    return _finish(concentration, "ng/uL", return_unit)


def gc_content(
    sequence: str,
    *,
    include_ambiguous: bool = False,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate GC content of a DNA or RNA sequence.

    Parameters
    ----------
    sequence:
        DNA/RNA sequence containing A, C, G, T, U, and N; whitespace and case
        are ignored. Other characters (including gaps and punctuation) raise
        an error rather than being silently discarded.
    include_ambiguous:
        If False (default), N bases are excluded from both GC and total counts.
        If True, N bases remain in the denominator, lowering the reported GC
        fraction. A sequence containing only N is undefined either way.
    return_unit:
        Optional output unit. The default is a dimensionless fraction (0-1);
        pass ``"percent"`` or ``"%"`` for a quantity such as 52.5%.

    Returns
    -------
    float or pint.Quantity
        Proportion of G and C bases among the counted bases. For example,
        ``"GGCCAATT"`` has GC content 0.5.
    """
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string of nucleotide letters.")
    cleaned = "".join(sequence.split()).upper()
    if not cleaned:
        raise ValueError("sequence must not be empty.")
    allowed = set("ACGTUN")
    invalid = sorted(set(cleaned) - allowed)
    if invalid:
        raise ValueError(
            "sequence contains unsupported characters: "
            + ", ".join(repr(char) for char in invalid)
            + ". Use A, C, G, T, U, and N only."
        )
    ambiguous = cleaned.count("N")
    unambiguous = len(cleaned) - ambiguous
    if unambiguous == 0:
        raise ValueError("GC content is undefined when no unambiguous bases are counted.")
    denominator = len(cleaned) if include_ambiguous else unambiguous
    gc = cleaned.count("G") + cleaned.count("C")
    return _finish(gc / denominator, "dimensionless", return_unit)


def dilution_volume(
    stock_concentration: Any,
    working_concentration: Any,
    final_volume: Any,
    *,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate the stock volume needed to prepare a diluted solution.

    ``C_stock * V_stock = C_working * V_final``, so
    ``V_stock = C_working * V_final / C_stock``. The remaining volume is diluent.

    Parameters
    ----------
    stock_concentration, working_concentration:
        Concentrations in mol/L (or compatible quantities), both > 0, with
        ``stock_concentration >= working_concentration``.
    final_volume:
        Desired final solution volume in litres (or a compatible quantity such
        as ``Q_(100, "mL")``), > 0.
    return_unit:
        Optional output unit such as ``"uL"``; otherwise a float in mL is
        returned.

    Returns
    -------
    float or pint.Quantity
        Required volume of stock solution, in mL by default.

    Notes
    -----
    Assumes volumes are additive. For very concentrated stock solutions or
    solutions in different solvents, prepare volumetrically rather than by
    simply adding volumes if accuracy matters.
    """
    c_stock = _as_magnitude(stock_concentration, "mol/L", "stock_concentration")
    c_working = _as_magnitude(working_concentration, "mol/L", "working_concentration")
    v_final_l = _as_magnitude(final_volume, "L", "final_volume")
    if c_stock <= 0 or c_working <= 0:
        raise ValueError("Stock and working concentrations must be greater than zero.")
    if c_working > c_stock:
        raise ValueError("working_concentration must not exceed stock_concentration.")
    if v_final_l <= 0:
        raise ValueError("final_volume must be greater than zero.")
    v_stock_ml = c_working * v_final_l / c_stock * 1000.0
    return _finish(v_stock_ml, "mL", return_unit)


def pcr_cycles_required(
    initial_copies: Any,
    target_copies: Any,
    *,
    efficiency: float = 1.0,
    rounding: str = "ceil",
) -> int:
    """Estimate PCR cycles needed to reach a target copy number.

    ``target_copies = initial_copies * (1 + efficiency) ** cycles``, solved for
    cycles and rounded as requested.

    Parameters
    ----------
    initial_copies:
        Initial template copy number, > 0 (dimensionless count or quantity).
    target_copies:
        Desired copy number, >= initial_copies and > 0.
    efficiency:
        Fractional per-cycle amplification efficiency, 0 < efficiency <= 1.
        The default 1.0 means exact doubling each cycle; a value of 0.9 means a
        1.9-fold increase per cycle.
    rounding:
        ``"ceil"`` (default, guarantees at least the target), ``"floor"``, or
        ``"nearest"``.

    Returns
    -------
    int
        Number of cycles after rounding. The result is zero when the target
        already equals the initial copy number.

    Notes
    -----
    This is an idealised geometric model. Real reactions plateau, have variable
    efficiency, and are affected by primers, inhibitors, and sampling. Use the
    result as an experimental starting point, not a guarantee.
    """
    if rounding not in {"ceil", "floor", "nearest"}:
        raise ValueError("rounding must be 'ceil', 'floor', or 'nearest'.")
    initial = _as_magnitude(initial_copies, "dimensionless", "initial_copies")
    target = _as_magnitude(target_copies, "dimensionless", "target_copies")
    eff = _real(efficiency, "efficiency")
    if initial <= 0 or target <= 0:
        raise ValueError("Copy numbers must be greater than zero.")
    if target < initial:
        raise ValueError("target_copies must not be less than initial_copies.")
    if not 0 < eff <= 1:
        raise ValueError("efficiency must be greater than 0 and at most 1.")
    if target == initial:
        return 0
    raw = math.log(target / initial) / math.log1p(eff)
    if rounding == "ceil":
        return int(math.ceil(raw - 1e-12))
    if rounding == "floor":
        return int(math.floor(raw + 1e-12))
    return int(math.floor(raw + 0.5))


def _validate_growth_inputs(
    initial_count: Any,
    final_count: Any,
    elapsed_time: Any,
    lag_time: Any,
    time_unit: str,
) -> tuple[float, float]:
    """Validate and return (final/initial ratio, elapsed growth duration)."""
    time_unit = _time_unit(time_unit)
    initial_value, _ = _source_magnitude(initial_count, "1", "initial_count")
    final_value, _ = _source_magnitude(final_count, "1", "final_count")
    if initial_value <= 0 or final_value <= 0:
        raise ValueError("initial_count and final_count must be greater than zero.")
    ratio = _ratio(final_count, initial_count, "final_count", "initial_count")
    if ratio <= 0:
        raise ValueError("final_count and initial_count must produce a positive ratio.")
    elapsed = _as_magnitude(elapsed_time, time_unit, "elapsed_time")
    lag = _as_magnitude(lag_time, time_unit, "lag_time")
    if elapsed <= lag:
        raise ValueError("elapsed_time must be greater than lag_time.")
    if lag < 0:
        raise ValueError("lag_time must not be negative.")
    return ratio, elapsed - lag


def specific_growth_rate(
    initial_count: Any,
    final_count: Any,
    elapsed_time: Any,
    *,
    lag_time: Any = 0.0,
    time_unit: str = "hour",
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate specific (exponential) growth rate between two counts.

    ``mu = ln(N_final / N_initial) / (elapsed_time - lag_time)``.

    Parameters
    ----------
    initial_count, final_count:
        Positive abundances (for example cells/mL or CFU/mL). Use compatible
        quantities for both, or bare numbers in the same arbitrary abundance
        unit. Only their ratio is needed.
    elapsed_time:
        Time from the start of the experiment to the final count, > lag_time.
        Quantities are converted; bare values use ``time_unit``.
    lag_time:
        Optional lag-phase duration excluded from growth, >= 0 and < elapsed
        time. Uses the same time basis/unit as elapsed_time. Default 0.
    time_unit:
        Unit for bare elapsed_time, lag_time, and the default output rate;
        default ``"hour"``.
    return_unit:
        Optional rate unit such as ``"1/min"``; otherwise a float in
        1/time_unit (hour^-1 by default).

    Returns
    -------
    float or pint.Quantity
        Specific growth rate. A negative value is possible if final abundance
        is below initial abundance (net decline).

    Notes
    -----
    This assumes exponential growth during the interval after any specified
    lag. It is not appropriate across a long stationary phase or for a curve
    that is not log-linear.
    """
    ratio, duration = _validate_growth_inputs(initial_count, final_count, elapsed_time, lag_time, time_unit)
    rate = math.log(ratio) / duration
    return _finish(rate, _reciprocal_unit(time_unit), return_unit)


def doubling_time(
    initial_count: Any,
    final_count: Any,
    elapsed_time: Any,
    *,
    lag_time: Any = 0.0,
    time_unit: str = "hour",
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate population doubling time from two abundances.

    ``doubling_time = (elapsed_time - lag_time) / log2(final_count / initial_count)``.

    Parameters
    ----------
    initial_count, final_count:
        Abundances with final_count > initial_count > 0. Pass compatible
        quantities for both, or bare numbers in the same arbitrary unit.
    elapsed_time:
        Time from the start to the final count, > lag_time. Quantities are
        converted; bare values use ``time_unit``.
    lag_time:
        Optional lag duration excluded from the calculation, >= 0 and less than
        elapsed_time. Uses the same time basis/unit as elapsed_time. Default 0.
    time_unit:
        Unit for bare times and the default output; default ``"hour"``.
    return_unit:
        Optional output unit such as ``"min"``; otherwise a float in time_unit.

    Returns
    -------
    float or pint.Quantity
        Time required for abundance to double during the exponential phase.
    """
    ratio, duration = _validate_growth_inputs(initial_count, final_count, elapsed_time, lag_time, time_unit)
    if ratio <= 1:
        raise ValueError("final_count must be greater than initial_count to define a doubling time.")
    result = duration * math.log(2.0) / math.log(ratio)
    return _finish(result, time_unit, return_unit)


def exponential_growth(
    initial_count: Any,
    growth_rate: Any,
    time: Any,
    *,
    time_unit: str = "hour",
    return_unit: str | None = None,
) -> float | Quantity:
    """Project abundance under unrestricted exponential growth.

    ``N(t) = N0 * exp(growth_rate * time)``.

    Parameters
    ----------
    initial_count:
        Initial abundance, >= 0. Use a quantity such as cells/mL to track its
        unit; bare inputs are treated as counts in the same unit as the result.
    growth_rate:
        Specific growth rate in 1/time_unit (or a compatible quantity such as
        1/min). It may be negative for net decline.
    time:
        Elapsed time in time_unit (or a compatible quantity), >= 0.
    time_unit:
        Time unit used for bare growth_rate and time and for conversion of
        quantities; default ``"hour"``.
    return_unit:
        Optional abundance unit for the returned quantity. Without it, a float
        is returned in the same abundance unit as initial_count.

    Returns
    -------
    float or pint.Quantity
        Projected abundance at ``time``.

    Notes
    -----
    Unrestricted exponential growth is only realistic while resources are
    non-limiting. For a resource-limited population, use ``logistic_growth``.
    """
    time_unit = _time_unit(time_unit)
    n0, count_unit = _source_magnitude(initial_count, "1", "initial_count")
    if n0 < 0:
        raise ValueError("initial_count must not be negative.")
    r = _as_magnitude(growth_rate, _reciprocal_unit(time_unit), "growth_rate")
    t = _as_magnitude(time, time_unit, "time")
    if t < 0:
        raise ValueError("time must not be negative.")
    try:
        projected = n0 * math.exp(r * t)
    except OverflowError as exc:
        raise ValueError("The projected abundance is too large to represent.") from exc
    return _finish(projected, count_unit, return_unit)


def logistic_growth(
    initial_count: Any,
    growth_rate: Any,
    time: Any,
    carrying_capacity: Any,
    *,
    time_unit: str = "day",
    return_unit: str | None = None,
) -> float | Quantity:
    """Project abundance under logistic growth with a carrying capacity.

    ``N(t) = K / (1 + ((K - N0) / N0) * exp(-r t))``.

    Parameters
    ----------
    initial_count:
        Initial abundance N0, > 0. Use a quantity such as cells/mL to track its
        unit; otherwise bare numbers share an arbitrary abundance unit.
    growth_rate:
        Intrinsic per-capita growth rate in 1/time_unit (or compatible
        quantity). Positive values produce a rising logistic curve.
    time:
        Elapsed time in time_unit (or compatible quantity), >= 0.
    carrying_capacity:
        Environmental carrying capacity K, greater than initial_count and in
        the same abundance unit (or a compatible quantity).
    time_unit:
        Unit used for bare growth_rate and time and for conversion of
        quantities; default ``"day"``.
    return_unit:
        Optional abundance unit such as ``"cells/mL"``; without it a float is
        returned in initial_count's abundance unit.

    Returns
    -------
    float or pint.Quantity
        Projected abundance at ``time``, between N0 and K for non-negative time
        and positive growth rate.

    Notes
    -----
    Assumes a closed population, a constant per-capita rate reduced linearly by
    density, and no explicit lag or Allee effect. The continuous-time solution
    starts at N0 and asymptotically approaches K.
    """
    time_unit = _time_unit(time_unit)
    n0, count_unit = _source_magnitude(initial_count, "1", "initial_count")
    if n0 <= 0:
        raise ValueError("initial_count must be greater than zero.")
    capacity_ratio = _ratio(carrying_capacity, initial_count, "carrying_capacity", "initial_count")
    if capacity_ratio <= 1:
        raise ValueError("carrying_capacity must be greater than initial_count.")
    r = _as_magnitude(growth_rate, _reciprocal_unit(time_unit), "growth_rate")
    t = _as_magnitude(time, time_unit, "time")
    if t < 0:
        raise ValueError("time must not be negative.")
    x = r * t
    a = capacity_ratio - 1.0
    if x >= 0:
        factor = math.exp(-x) if x < 745 else 0.0
        projected = capacity_ratio * n0 / (1.0 + a * factor)
    else:
        factor = math.exp(x) if x > -745 else 0.0
        projected = capacity_ratio * n0 * factor / (factor + a)
    return _finish(projected, count_unit, return_unit)


def hardy_weinberg(
    allele_frequency: Any,
    *,
    as_percent: bool = False,
) -> dict[str, float]:
    """Calculate Hardy-Weinberg genotype frequencies for a biallelic locus.

    For a dominant allele frequency p and q = 1 - p, the expected frequencies
    are ``AA = p^2``, ``Aa = 2pq``, and ``aa = q^2``.

    Parameters
    ----------
    allele_frequency:
        Frequency p of the dominant/reference allele, between 0 and 1 inclusive.
        A dimensionless quantity such as ``Q_(0.4, "")`` is accepted.
    as_percent:
        If True, return percentages (summing to 100) instead of proportions.

    Returns
    -------
    dict[str, float]
        Keys ``"AA"``, ``"Aa"``, and ``"aa"`` with the predicted genotype
        frequencies.

    Notes
    -----
    Assumes a large, randomly mating diploid population with no selection,
    mutation, migration, or genetic drift, and no sex-linked or assortative
    effects. These are expected equilibrium frequencies, not a test of whether
    observed genotype counts fit Hardy-Weinberg proportions.
    """
    p = _as_magnitude(allele_frequency, "dimensionless", "allele_frequency")
    if p < 0 or p > 1:
        raise ValueError("allele_frequency must be between 0 and 1 (inclusive).")
    q = 1.0 - p
    scale = 100.0 if as_percent else 1.0
    return {"AA": scale * p * p, "Aa": scale * 2.0 * p * q, "aa": scale * q * q}


def allele_frequency(
    homozygous_dominant: int,
    heterozygous: int,
    homozygous_recessive: int,
    *,
    allele: str = "dominant",
    as_percent: bool = False,
) -> float:
    """Estimate a biallelic allele frequency from diploid genotype counts.

    Parameters
    ----------
    homozygous_dominant, heterozygous, homozygous_recessive:
        Non-negative whole-number counts of AA, Aa, and aa individuals. The
        total number of genotyped individuals must be positive.
    allele:
        ``"dominant"`` (default) returns p = (2*AA + Aa)/(2N);
        ``"recessive"`` returns q = (2*aa + Aa)/(2N).
    as_percent:
        If True, return a percentage rather than a proportion.

    Returns
    -------
    float
        Estimated allele frequency between 0 and 1 (or 0 and 100 as percent).

    Notes
    -----
    The estimator treats both alleles equally in heterozygotes and assumes the
    genotypes are from a diploid, sexually reproducing organism. Sampling error
    is not included.
    """
    if allele not in {"dominant", "recessive"}:
        raise ValueError("allele must be 'dominant' or 'recessive'.")
    aa_dom = _count(homozygous_dominant, "homozygous_dominant")
    hetero = _count(heterozygous, "heterozygous")
    aa_rec = _count(homozygous_recessive, "homozygous_recessive")
    total = aa_dom + hetero + aa_rec
    if total <= 0:
        raise ValueError("At least one individual must be genotyped.")
    numerator = (2 * aa_dom + hetero) if allele == "dominant" else (2 * aa_rec + hetero)
    frequency = numerator / (2.0 * total)
    return frequency * 100.0 if as_percent else frequency


def expected_heterozygosity(
    allele_frequencies: Sequence[float],
    *,
    sample_size: int | None = None,
    unbiased: bool = False,
    as_percent: bool = False,
) -> float:
    """Calculate expected heterozygosity (Nei's gene diversity) across alleles.

    ``H_e = 1 - sum(p_i^2)``.

    Parameters
    ----------
    allele_frequencies:
        A one-dimensional sequence of non-negative allele frequencies that sums
        to 1 (within numerical tolerance). Frequencies from all alleles at the
        locus should be included.
    sample_size:
        Number of gene copies sampled, required when unbiased=True. For a
        diploid locus in N individuals this is normally 2N. Must be >= 2.
    unbiased:
        If True, apply the Nei unbiased correction ``n/(n-1) * H_e`` using
        sample_size. The default False returns the plug-in estimate.
    as_percent:
        If True, return heterozygosity as a percentage.

    Returns
    -------
    float
        Expected heterozygosity between 0 and 1 (or percent when requested).
        The bias-corrected estimate can slightly exceed 1 in small samples or
        when many rare alleles are present.

    Notes
    -----
    Expected heterozygosity is the probability that two randomly drawn alleles
    differ. It is also called gene diversity. It is distinct from observed
    heterozygosity and from the inbreeding coefficient.
    """
    frequencies = _vector(allele_frequencies, "allele_frequencies")
    total = float(np.sum(frequencies))
    if not math.isclose(total, 1.0, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError("allele_frequencies must sum to 1 within numerical tolerance.")
    heterozygosity = 1.0 - float(np.sum(frequencies**2))
    if unbiased:
        if sample_size is None:
            raise ValueError("sample_size is required when unbiased=True.")
        n = _real(sample_size, "sample_size")
        if n <= 1 or not n.is_integer():
            raise ValueError("sample_size must be a whole number of at least 2 gene copies.")
        heterozygosity *= n / (n - 1.0)
    return heterozygosity * 100.0 if as_percent else heterozygosity
