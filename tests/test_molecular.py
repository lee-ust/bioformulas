import math

import pytest

from bioformulas import (
    Q_,
    UnitError,
    UnitMismatchError,
    allele_frequency,
    dilution_volume,
    dna_concentration,
    doubling_time,
    expected_heterozygosity,
    exponential_growth,
    gc_content,
    half_life_from_rate_constant,
    hardy_weinberg,
    logistic_growth,
    pcr_cycles_required,
    specific_growth_rate,
)


def test_dna_concentration_absorbance_blank_path_and_units():
    assert dna_concentration(1.0) == pytest.approx(50.0)
    assert dna_concentration(1.0, extinction_coefficient=33.0) == pytest.approx(33.0)
    assert dna_concentration(1.0, dilution_factor=2.0) == pytest.approx(100.0)
    assert dna_concentration(1.0, path_length=1.0) == pytest.approx(500.0)
    assert dna_concentration(Q_(0.5, "dimensionless"), blank_absorbance=0.1) == pytest.approx(20.0)
    assert dna_concentration(1.0, path_length=Q_(0.1, "cm")) == pytest.approx(500.0)
    result = dna_concentration(1.0, return_unit="ug/mL")
    assert result.magnitude == pytest.approx(50.0)
    assert result.is_compatible_with("g/L")
    assert dna_concentration(1.0, extinction_coefficient=Q_(50, "ug/mL")) == pytest.approx(50.0)
    with pytest.raises(ValueError):
        dna_concentration(0.1, blank_absorbance=0.2)
    with pytest.raises(ValueError):
        dna_concentration(1.0, path_length=0)
    with pytest.raises(ValueError):
        dna_concentration(1.0, dilution_factor=0)
    with pytest.raises(UnitMismatchError):
        dna_concentration(Q_(1, "mm"))


def test_gc_content_case_whitespace_ambiguous_and_percent():
    assert gc_content("GGCCAATT") == pytest.approx(0.5)
    assert gc_content("  ggcc\naatt \t") == pytest.approx(0.5)
    assert gc_content("GGCNNAATT") == pytest.approx(3 / 7)
    assert gc_content("GGCNNAATT", include_ambiguous=True) == pytest.approx(1 / 3)
    assert gc_content("GGGAAA", return_unit="%").magnitude == pytest.approx(50.0)
    percent = gc_content("GGCCAATT", return_unit="percent")
    assert percent.magnitude == pytest.approx(50.0)
    with pytest.raises(ValueError):
        gc_content("GGCCAATTX")
    with pytest.raises(ValueError):
        gc_content("NNNN")
    with pytest.raises(ValueError):
        gc_content("NNN", include_ambiguous=True)
    with pytest.raises(ValueError):
        gc_content("   ")
    with pytest.raises(TypeError):
        gc_content(None)


def test_dilution_volume_units_and_constraints():
    assert dilution_volume(1.0, 0.1, Q_(100, "mL")) == pytest.approx(10.0)
    assert dilution_volume(Q_(1000, "mmol/L"), Q_(100, "mmol/L"), Q_(0.1, "L")) == pytest.approx(10.0)
    assert dilution_volume(1.0, 0.1, Q_(100, "mL"), return_unit="uL").magnitude == pytest.approx(10_000.0)
    assert dilution_volume(1.0, 1.0, 0.25) == pytest.approx(250.0)
    with pytest.raises(ValueError):
        dilution_volume(0.1, 1.0, 0.1)
    with pytest.raises(ValueError):
        dilution_volume(1.0, 2.0, 0.1)
    with pytest.raises(ValueError):
        dilution_volume(1.0, 0.1, 0)
    with pytest.raises(UnitMismatchError):
        dilution_volume(Q_(1, "mg/L"), Q_(1, "mol/L"), 0.1)


def test_pcr_cycles_required_geometric_model_and_rounding():
    assert pcr_cycles_required(1, 1024) == 10
    assert pcr_cycles_required(1e3, 1e9) == 20
    raw = math.log(1e6) / math.log(1.9)
    assert pcr_cycles_required(1000, 1e9, efficiency=0.9, rounding="ceil") == math.ceil(raw - 1e-12)
    assert pcr_cycles_required(1000, 1e9, efficiency=0.9, rounding="floor") == math.floor(raw + 1e-12)
    assert pcr_cycles_required(1000, 1e9, efficiency=0.9, rounding="nearest") == int(math.floor(raw + 0.5))
    assert pcr_cycles_required(100, 100, efficiency=0.8) == 0
    with pytest.raises(ValueError):
        pcr_cycles_required(100, 50)
    with pytest.raises(ValueError):
        pcr_cycles_required(100, 1000, efficiency=0)
    with pytest.raises(ValueError):
        pcr_cycles_required(100, 1000, efficiency=1.1)
    with pytest.raises(ValueError):
        pcr_cycles_required(100, 1000, rounding="exact")


def test_specific_growth_rate_lag_and_units():
    assert specific_growth_rate(100, 800, 3) == pytest.approx(math.log(8) / 3)
    assert specific_growth_rate(100, 800, 3, lag_time=1) == pytest.approx(math.log(8) / 2)
    rate = specific_growth_rate(
        Q_(1e5, "cells/mL"), Q_(8e5, "cells/mL"), Q_(180, "min"), lag_time=Q_(1, "hour"), return_unit="1/min"
    )
    assert rate.magnitude == pytest.approx(math.log(8) / 120)
    assert rate.is_compatible_with("1/s")
    assert specific_growth_rate(100, 100, 3) == pytest.approx(0.0)
    assert specific_growth_rate(100, 50, 2) < 0
    with pytest.raises(UnitError):
        specific_growth_rate(Q_(1, "mol/L"), 2, 1)
    with pytest.raises(ValueError):
        specific_growth_rate(100, 800, 1, lag_time=1)
    with pytest.raises(ValueError):
        specific_growth_rate(0, 800, 1)
    with pytest.raises(UnitMismatchError):
        specific_growth_rate(100, 800, 1, time_unit="meter")


def test_doubling_time_lag_units_and_constraints():
    assert doubling_time(100, 800, 3) == pytest.approx(1.0)
    assert doubling_time(100, 800, 3, lag_time=1) == pytest.approx(2.0 / 3.0)
    assert doubling_time(1e3, 1e4, 10) == pytest.approx(10 / math.log2(10))
    result = doubling_time(
        Q_(1e5, "cells/mL"), Q_(8e5, "cells/mL"), Q_(3, "hour"), return_unit="min"
    )
    assert result.magnitude == pytest.approx(60.0)
    assert result.is_compatible_with("s")
    with pytest.raises(ValueError):
        doubling_time(800, 100, 3)
    with pytest.raises(ValueError):
        doubling_time(100, 100, 3)
    with pytest.raises(ValueError):
        doubling_time(100, 800, 0)


def test_exponential_growth_units_and_stability():
    assert exponential_growth(100, 0.5, 2) == pytest.approx(100 * math.exp(1))
    result = exponential_growth(
        Q_(1e5, "cells/mL"), Q_(0.5, "1/hour"), Q_(2, "hour")
    )
    assert result == pytest.approx(1e5 * math.exp(1))
    as_volume = exponential_growth(
        Q_(1e5, "cells/mL"), Q_(0.5, "1/hour"), Q_(2, "hour"), return_unit="1/L"
    )
    assert as_volume.magnitude == pytest.approx(1e5 * math.exp(1) * 1000)
    assert as_volume.is_compatible_with("1/L")
    assert exponential_growth(100, -0.5, 2) == pytest.approx(100 * math.exp(-1))
    assert exponential_growth(0, 1, 2) == 0
    with pytest.raises(ValueError):
        exponential_growth(10, 1, -1)
    with pytest.raises(ValueError):
        exponential_growth(-1, 1, 1)
    with pytest.raises(UnitMismatchError):
        exponential_growth(10, 1, 1, time_unit="kilogram")


def test_logistic_growth_midpoint_limits_and_units():
    n0, k, r = 10.0, 1000.0, 1.0
    midpoint_time = math.log((k - n0) / n0) / r
    assert logistic_growth(n0, r, 0, k) == pytest.approx(n0)
    assert logistic_growth(n0, r, midpoint_time, k) == pytest.approx(500.0)
    assert logistic_growth(n0, r, 100, k) == pytest.approx(k, rel=1e-9)
    result = logistic_growth(
        Q_(1e4, "cells/mL"), Q_(1, "1/day"), Q_(24, "hour"), Q_(1e6, "cells/mL")
    )
    expected = 1e6 / (1 + 99 * math.exp(-1))
    assert result == pytest.approx(expected)
    as_liter = logistic_growth(
        Q_(1e4, "cells/mL"), Q_(1, "1/day"), Q_(24, "hour"), Q_(1e6, "cells/mL"), return_unit="1/L"
    )
    assert as_liter.magnitude == pytest.approx(expected * 1000)
    # Negative rate is valid in the differential equation and should decline.
    assert logistic_growth(100, -1, 100, 1000) < 100
    with pytest.raises(ValueError):
        logistic_growth(100, 1, 0, 100)
    with pytest.raises(ValueError):
        logistic_growth(0, 1, 0, 100)
    with pytest.raises(UnitError):
        logistic_growth(Q_(100, "cells/mL"), 1, 0, Q_(1000, "cells/m**2"))
    with pytest.raises(UnitMismatchError):
        logistic_growth(100, 1, 0, 1000, time_unit="meter")


def test_hardy_weinberg_and_allele_frequency():
    freqs = hardy_weinberg(0.4)
    assert freqs == pytest.approx({"AA": 0.16, "Aa": 0.48, "aa": 0.36})
    assert sum(freqs.values()) == pytest.approx(1.0)
    assert sum(hardy_weinberg(Q_(40, "%")).values()) == pytest.approx(1.0)
    assert sum(hardy_weinberg(Q_(40, "%"), as_percent=True).values()) == pytest.approx(100.0)
    assert hardy_weinberg(0) == pytest.approx({"AA": 0.0, "Aa": 0.0, "aa": 1.0})
    with pytest.raises(ValueError):
        hardy_weinberg(1.1)
    assert allele_frequency(40, 40, 20) == pytest.approx(0.6)
    assert allele_frequency(40, 40, 20, allele="recessive") == pytest.approx(0.4)
    assert allele_frequency(40, 40, 20, as_percent=True) == pytest.approx(60.0)
    with pytest.raises(ValueError):
        allele_frequency(0, 0, 0)
    with pytest.raises(ValueError):
        allele_frequency(1.5, 0, 0)
    with pytest.raises(ValueError):
        allele_frequency(1, 1, 1, allele="both")


def test_expected_heterozygosity_and_unbiased_correction():
    assert expected_heterozygosity([0.6, 0.4]) == pytest.approx(0.48)
    assert expected_heterozygosity([0.6, 0.4], as_percent=True) == pytest.approx(48.0)
    assert expected_heterozygosity([0.25, 0.25, 0.5]) == pytest.approx(0.625)
    assert expected_heterozygosity([0.25, 0.25, 0.5], unbiased=True, sample_size=20) == pytest.approx(
        0.625 * 20 / 19
    )
    assert expected_heterozygosity([1.0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        expected_heterozygosity([0.2, 0.2])
    with pytest.raises(ValueError):
        expected_heterozygosity([-0.2, 1.2])
    with pytest.raises(ValueError):
        expected_heterozygosity([0.5, 0.5], unbiased=True)
    with pytest.raises(ValueError):
        expected_heterozygosity([0.5, 0.5], unbiased=True, sample_size=1)


def test_growth_time_unit_can_be_a_reciprocal_composite():
    # time_unit='1/Hz' is one second. The reciprocal rate unit must be hertz,
    # not the accidentally parsed '1/1/Hz'.
    rate = specific_growth_rate(1, 2, 1, time_unit="1/Hz", return_unit="1/min")
    assert rate.magnitude == pytest.approx(math.log(2) * 60)
    half_life = half_life_from_rate_constant(
        Q_(1.0, "hertz"), time_unit="1/Hz", return_unit="min"
    )
    assert half_life.magnitude == pytest.approx(math.log(2) / 60)
    assert exponential_growth(1, Q_(math.log(2), "hertz"), 1, time_unit="1/Hz") == pytest.approx(2.0)
