import math

import pytest

from bioformulas import (
    Q_,
    UnitMismatchError,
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


def test_mark_recapture_estimators_and_validation():
    assert mark_recapture_estimate(100, 100, 20, method="lincoln_petersen") == pytest.approx(500.0)
    assert mark_recapture_estimate(100, 100, 20, method="chapman") == pytest.approx(101 * 101 / 21 - 1)
    assert mark_recapture_estimate(100, 100, 20) == pytest.approx(101 * 101 / 21 - 1)
    assert mark_recapture_estimate(100, 100, 100, method="lincoln_petersen") == pytest.approx(100.0)
    with pytest.raises(ValueError):
        mark_recapture_estimate(100, 100, 0)
    with pytest.raises(ValueError):
        mark_recapture_estimate(10, 100, 20)
    with pytest.raises(ValueError):
        mark_recapture_estimate(100, 100, 20, method="jolly_seber")
    with pytest.raises(ValueError):
        mark_recapture_estimate(1.5, 100, 20)


def test_shannon_diversity_bases_effective_number_and_input_validation():
    assert shannon_diversity([10, 10]) == pytest.approx(math.log(2))
    assert shannon_diversity([10, 10], base="2") == pytest.approx(1.0)
    assert shannon_diversity([10, 10], base="10") == pytest.approx(math.log10(2))
    assert shannon_diversity([10, 10], base=2) == pytest.approx(1.0)
    assert shannon_diversity([10, 10], as_effective_number=True) == pytest.approx(2.0)
    assert shannon_diversity([10, 10], base=2, as_effective_number=True) == pytest.approx(2.0)
    assert shannon_diversity([5, 0, 5]) == pytest.approx(math.log(2))
    assert shannon_diversity([3]) == pytest.approx(0.0)
    assert shannon_diversity([0.5, 0.5]) == pytest.approx(math.log(2))
    with pytest.raises(ValueError):
        shannon_diversity([0, 0])
    with pytest.raises(ValueError):
        shannon_diversity([1, -1])
    with pytest.raises(ValueError):
        shannon_diversity([1, 2], base=1)
    with pytest.raises(ValueError):
        shannon_diversity([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        shannon_diversity([1, float("nan")])


def test_simpson_variants_and_finite_sample_correction():
    assert simpson_diversity([5, 5], index="gini_simpson") == pytest.approx(0.5)
    assert simpson_diversity([5, 5], index="simpson_d") == pytest.approx(0.5)
    assert simpson_diversity([5, 5], index="inverse_simpson") == pytest.approx(2.0)
    assert simpson_diversity([1, 1, 1]) == pytest.approx(2 / 3)
    assert simpson_diversity([1, 1, 1], index="dominance") == pytest.approx(1 / 3)
    assert simpson_diversity([1, 1, 1], index="inverse_simpson") == pytest.approx(3.0)
    assert simpson_diversity([1, 1, 1], index="simpson_d") == pytest.approx(1 / 3)
    # Finite-sample dominance uses n_i(n_i - 1) / (N(N - 1)); Gini-Simpson is 1 - dominance.
    assert simpson_diversity([5, 5], index="dominance", finite_sample=True) == pytest.approx(4 / 9)
    assert simpson_diversity([5, 5], finite_sample=True) == pytest.approx(5 / 9)
    assert simpson_diversity([5, 5], index="simpson_d", finite_sample=True) == pytest.approx(4 / 9)
    assert simpson_diversity([1, 1, 1], index="dominance", finite_sample=True) == pytest.approx(0.0)
    assert simpson_diversity([1, 1, 1], finite_sample=True) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        simpson_diversity([5, 5], index="inverse_simpson", finite_sample=True)
    with pytest.raises(ValueError):
        simpson_diversity([0.5, 0.5], finite_sample=True)
    with pytest.raises(ValueError):
        simpson_diversity([1, 2], index="not_an_index")
    with pytest.raises(ValueError):
        simpson_diversity([0, 0])


def test_pielou_evenness_richness_and_margalef():
    assert pielou_evenness([10, 10, 10]) == pytest.approx(1.0)
    assert pielou_evenness([10, 10], base="2") == pytest.approx(1.0)
    assert pielou_evenness([10, 0, 0]) == pytest.approx(1.0)
    expected = -sum(p * math.log(p) for p in [0.8, 0.2]) / math.log(2)
    assert pielou_evenness([8, 2]) == pytest.approx(expected)
    assert pielou_evenness([8, 2], base=10) == pytest.approx(expected)
    assert species_richness([0, 1, 2, 100]) == 3
    assert species_richness([0, 1, 2, 100], threshold=1) == 2
    assert species_richness([0, 0, 0]) == 0
    with pytest.raises(ValueError):
        species_richness([1, 2], threshold=-1)
    assert margalef_richness([10, 10, 10]) == pytest.approx(2 / math.log(30))
    assert margalef_richness([10, 10, 10], log_base="10") == pytest.approx(2 / math.log10(30))
    assert margalef_richness([2, 0, 0]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        margalef_richness([0, 0, 0])
    with pytest.raises(ValueError):
        margalef_richness([1], log_base=1)
    with pytest.raises(ValueError):
        pielou_evenness([0, 0])


def test_bray_curtis_and_jaccard_versions():
    assert bray_curtis_dissimilarity([1, 2, 3], [3, 2, 1]) == pytest.approx(1 / 3)
    assert bray_curtis_dissimilarity([1, 2, 3], [3, 2, 1], similarity=True) == pytest.approx(2 / 3)
    assert bray_curtis_dissimilarity([2, 4, 6], [6, 4, 2]) == pytest.approx(1 / 3)
    assert bray_curtis_dissimilarity([1, 2], [1, 2]) == pytest.approx(0.0)
    assert jaccard_similarity([1, 2, 0], [2, 0, 1]) == pytest.approx(1 / 3)
    assert jaccard_similarity([1, 2, 0], [2, 0, 1], distance=True) == pytest.approx(2 / 3)
    assert jaccard_similarity([1, 2, 0], [2, 1, 0], quantitative=True) == pytest.approx(0.5)
    assert jaccard_similarity([1, 0, 0], [0, 0, 1]) == pytest.approx(0.0)
    assert jaccard_similarity([1, 1, 0], [1, 1, 0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        bray_curtis_dissimilarity([1, 2], [1])
    with pytest.raises(ValueError):
        bray_curtis_dissimilarity([0, 0], [0, 0])
    with pytest.raises(ValueError):
        jaccard_similarity([0, 0], [0, 0])
    with pytest.raises(ValueError):
        jaccard_similarity([1, -1], [1, 1])


def test_photosynthesis_models_and_dark_respiration():
    pmax, alpha, light = 10.0, 0.05, 100.0
    x = alpha * light / pmax
    assert photosynthesis_light_response(light, pmax, alpha) == pytest.approx(pmax * x / (1 + x))
    exponential = pmax * (1 - math.exp(-x))
    assert photosynthesis_light_response(light, pmax, alpha, model="exponential") == pytest.approx(exponential)
    assert photosynthesis_light_response(light, pmax, alpha, dark_respiration=1.0) == pytest.approx(
        pmax * x / (1 + x) - 1.0
    )
    assert photosynthesis_light_response(0, pmax, alpha) == pytest.approx(0.0)
    assert photosynthesis_light_response(0, pmax, alpha, dark_respiration=1.0) == pytest.approx(-1.0)
    assert photosynthesis_light_response(light, pmax, 0) == pytest.approx(0.0)
    converted = photosynthesis_light_response(
        Q_(100, "umol/(m**2*s)"),
        Q_(10, "umol/(m**2*s)"),
        0.05,
        dark_respiration=Q_(1, "umol/(m**2*s)"),
        return_unit="mmol/(m**2*h)",
    )
    assert converted.magnitude == pytest.approx((pmax * x / (1 + x) - 1.0) * 3600 / 1000)
    assert converted.is_compatible_with("mmol/(m**2*h)")
    with pytest.raises(ValueError):
        photosynthesis_light_response(-1, pmax, alpha)
    with pytest.raises(ValueError):
        photosynthesis_light_response(light, 0, alpha)
    with pytest.raises(ValueError):
        photosynthesis_light_response(light, pmax, alpha, model="linear")
    with pytest.raises(UnitMismatchError):
        photosynthesis_light_response(Q_(100, "m"), pmax, alpha)


def test_holling_functional_response_types_two_and_three():
    # Type II: a N / (1 + a h N) = 8 / 5 per day.
    q = holling_functional_response(
        Q_(4, "1/m**2"), Q_(2, "m**2/day"), Q_(0.5, "day"), return_unit="1/hour"
    )
    assert q.magnitude == pytest.approx(1.6 / 24)
    assert q.is_compatible_with("1/hour")
    assert holling_functional_response(4, 2, 0.5) == pytest.approx(1.6)
    # An hourly attack coefficient is converted to the canonical daily unit.
    assert holling_functional_response(
        Q_(4, "1/m**2"), Q_(2 / 24, "m**2/hour"), Q_(0.5, "day")
    ) == pytest.approx(1.6)
    # At high density the rate approaches 1 / handling_time.
    assert holling_functional_response(1e7, 2, 0.5) == pytest.approx(2.0)
    # Generalised Type III-like shape, n = 2. Units of attack_rate become m^4/day.
    type_three = holling_functional_response(
        Q_(2, "1/m**2"), Q_(0.2, "m**4/day"), Q_(0.5, "day"), hill_exponent=2
    )
    assert type_three == pytest.approx((0.2 * 4) / (1 + 0.5 * 0.2 * 4))
    assert holling_functional_response(0, 2, 0.5) == pytest.approx(0.0)
    # Zero handling time leaves the attack-limited rate a N^n.
    assert holling_functional_response(5, 0.3, 0) == pytest.approx(1.5)
    with pytest.raises(ValueError):
        holling_functional_response(4, 2, 0.5, hill_exponent=0)
    with pytest.raises(ValueError):
        holling_functional_response(-1, 2, 0.5)
    with pytest.raises(UnitMismatchError):
        holling_functional_response(4, Q_(2, "m**2"), Q_(0.5, "day"))
    with pytest.raises(UnitMismatchError):
        holling_functional_response(Q_(4, "m**2"), 2, 0.5)


def test_species_area_relationship_and_unit_consistency():
    assert species_area_relationship(100, 10, 0.25) == pytest.approx(10 * math.sqrt(10))
    assert species_area_relationship(Q_(100, "m**2"), 10, 0.25) == pytest.approx(10 * math.sqrt(10))
    assert species_area_relationship(Q_(1, "ha"), 10, 0.25, area_unit="ha") == pytest.approx(10.0)
    assert species_area_relationship(Q_(10000, "m**2"), 10, 0.25, area_unit="ha") == pytest.approx(10.0)
    with pytest.raises(ValueError):
        species_area_relationship(0, 10, 0.25)
    with pytest.raises(ValueError):
        species_area_relationship(100, 0, 0.25)
    with pytest.raises(ValueError):
        species_area_relationship(100, 10, 0)
    with pytest.raises(UnitMismatchError):
        species_area_relationship(100, 10, 0.25, area_unit="liter")
    with pytest.raises(UnitMismatchError):
        species_area_relationship(Q_(100, "m**2"), 10, 0.25, area_unit="banana")


def test_trophic_transfer_efficiency_units_and_validation():
    assert trophic_transfer_efficiency(100, 1000) == pytest.approx(0.1)
    assert trophic_transfer_efficiency(100, 1000, as_percent=True) == pytest.approx(10.0)
    assert trophic_transfer_efficiency(
        Q_(2, "kJ/(m**2*day)"), Q_(10, "kJ/(m**2*day)")
    ) == pytest.approx(0.2)
    assert trophic_transfer_efficiency(
        Q_(200, "g C/(m**2*yr)"), Q_(1000, "g C/(m**2*yr)"), as_percent=True
    ) == pytest.approx(20.0)
    with pytest.raises(UnitMismatchError):
        trophic_transfer_efficiency(Q_(100, "g/(m**2*day)"), Q_(1, "kJ/(m**2*day)"))
    with pytest.raises(ValueError):
        trophic_transfer_efficiency(100, 0)
    with pytest.raises(ValueError):
        trophic_transfer_efficiency(-1, 10)
