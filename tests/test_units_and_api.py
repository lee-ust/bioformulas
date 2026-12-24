import inspect

import pytest

import bioformulas
from bioformulas import (
    FORMULA_FUNCTIONS,
    Q_,
    Quantity,
    UnitMismatchError,
    stats_summary,
)


def test_public_formula_catalog_has_at_least_thirty_unique_documented_functions():
    names = [function.__name__ for function in FORMULA_FUNCTIONS]
    assert len(names) == 45
    assert len(set(names)) == 45
    assert len(names) >= 30
    for name in names:
        assert hasattr(bioformulas, name)
        assert name in bioformulas.__all__
        function = getattr(bioformulas, name)
        assert callable(function)
        assert "Parameters" in (function.__doc__ or "")
        assert "Returns" in (function.__doc__ or "")


def test_every_formula_offers_at_least_one_optional_parameter():
    for function in FORMULA_FUNCTIONS:
        signature = inspect.signature(function)
        has_optional = any(
            parameter.default is not inspect.Parameter.empty
            for parameter in signature.parameters.values()
        )
        assert has_optional, f"{function.__name__} has no parameter with a default"


def test_quantity_alias_registry_and_biological_count_units():
    q = Q_(140, "mmol/L")
    assert isinstance(q, Quantity)
    assert q.to("mol/L").magnitude == pytest.approx(0.14)
    assert Q_(1e5, "cells/mL").to("1/L").magnitude == pytest.approx(1e8)
    assert Q_(250, "CFU/mL").to("1/mL").magnitude == pytest.approx(250)
    assert Q_(1000, "copies").to("dimensionless").magnitude == pytest.approx(1000)
    assert Q_(2, "individuals/m**2").to("1/m**2").magnitude == pytest.approx(2)


def test_return_unit_must_be_compatible_or_known():
    with pytest.raises(UnitMismatchError):
        bioformulas.nernst_equation(140, 5, return_unit="meter")
    with pytest.raises(UnitMismatchError):
        bioformulas.nernst_equation(140, 5, return_unit="not_a_unit")
    with pytest.raises(UnitMismatchError):
        bioformulas.cardiac_output(72, 70, return_unit="mol/L")


def test_scalar_formulas_reject_arrays_and_nonfinite():
    with pytest.raises(TypeError):
        bioformulas.buffer_ratio([1, 2], 7.0)
    with pytest.raises(ValueError):
        bioformulas.buffer_ratio(float("nan"), 7.0)
    with pytest.raises(ValueError):
        bioformulas.buffer_ratio(float("inf"), 7.0)
    with pytest.raises(TypeError):
        bioformulas.buffer_ratio(True, 7.0)


def test_stats_summary_is_public_and_annotated():
    assert callable(stats_summary)
    assert "StatsReport" in bioformulas.__all__
    assert bioformulas.__version__ == "0.1.0"
    doc = stats_summary.__doc__ or ""
    for word in ("comparisons", "group_column", "pair_column", "test", "correction", "units"):
        assert word in doc
