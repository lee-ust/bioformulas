import math

import pytest

from bioformulas import (
    Q_,
    UnitError,
    UnitMismatchError,
    alveolar_gas_equation,
    cardiac_output,
    first_order_decay,
    half_life_from_rate_constant,
    logistic_dose_response,
    mean_arterial_pressure,
)


def test_cardiac_output_units_and_validation():
    assert cardiac_output(72, 70) == pytest.approx(5.04)
    assert cardiac_output(Q_(72, "1/min"), Q_(70, "mL")) == pytest.approx(5.04)
    ml_per_min = cardiac_output(72, 70, return_unit="mL/min")
    assert ml_per_min.magnitude == pytest.approx(5040.0)
    assert ml_per_min.is_compatible_with("L/min")
    assert cardiac_output(Q_(1, "1/s"), Q_(0.07, "L")) == pytest.approx(4.2)
    assert cardiac_output(72, 0) == 0
    with pytest.raises(ValueError):
        cardiac_output(0, 70)
    with pytest.raises(ValueError):
        cardiac_output(72, -1)
    with pytest.raises(UnitMismatchError):
        cardiac_output(Q_(72, "meter"), 70)
    with pytest.raises(UnitMismatchError):
        cardiac_output(72, Q_(70, "meter"))


def test_mean_arterial_pressure_formula_weights_and_validation():
    assert mean_arterial_pressure(120, 80) == pytest.approx(80 + 40 / 3)
    assert mean_arterial_pressure(120, 80, systolic_weight=0.5) == pytest.approx(100.0)
    assert mean_arterial_pressure(120, 80, systolic_weight=0) == pytest.approx(80.0)
    assert mean_arterial_pressure(120, 80, systolic_weight=1) == pytest.approx(120.0)
    assert mean_arterial_pressure(Q_(120, "mmHg"), Q_(80, "mmHg")) == pytest.approx(80 + 40 / 3)
    kpa = mean_arterial_pressure(120, 80, return_unit="kPa")
    assert kpa.magnitude == pytest.approx(Q_(80 + 40 / 3, "mmHg").to("kPa").magnitude)
    assert kpa.is_compatible_with("kPa")
    assert mean_arterial_pressure(80, 80) == pytest.approx(80.0)
    with pytest.raises(ValueError):
        mean_arterial_pressure(80, 120)
    with pytest.raises(ValueError):
        mean_arterial_pressure(120, 80, systolic_weight=1.1)
    with pytest.raises(ValueError):
        mean_arterial_pressure(0, 0)
    with pytest.raises(UnitMismatchError):
        mean_arterial_pressure(Q_(120, "meter"), 80)


def test_alveolar_gas_equation_defaults_percent_and_units():
    expected = 0.21 * (760 - 47) - 40 / 0.8
    assert alveolar_gas_equation(0.21) == pytest.approx(expected)
    assert alveolar_gas_equation(Q_(21, "%")) == pytest.approx(expected)
    assert alveolar_gas_equation(0.21, return_unit="kPa").magnitude == pytest.approx(
        Q_(expected, "mmHg").to("kPa").magnitude
    )
    assert alveolar_gas_equation(1.0) == pytest.approx((760 - 47) - 50)
    assert alveolar_gas_equation(0.21, atmospheric_pressure=Q_(101.325, "kPa")) == pytest.approx(
        0.21 * (Q_(101.325, "kPa").to("mmHg").magnitude - 47) - 50
    )
    with pytest.raises(ValueError):
        alveolar_gas_equation(1.1)
    with pytest.raises(ValueError):
        alveolar_gas_equation(0.21, water_vapor_pressure=800)
    with pytest.raises(ValueError):
        alveolar_gas_equation(0.21, respiratory_quotient=0)
    with pytest.raises(ValueError):
        alveolar_gas_equation(0.21, atmospheric_pressure=0)
    with pytest.raises(UnitMismatchError):
        alveolar_gas_equation(Q_(21, "mmHg"))
    with pytest.raises(ValueError):
        alveolar_gas_equation(0.05, arterial_co2=60)
    assert alveolar_gas_equation(
        0.21, respiratory_quotient=Q_(0.8, "")
    ) == pytest.approx(expected)


def test_logistic_dose_response_increasing_decreasing_and_units():
    ec50 = 1e-6
    assert logistic_dose_response(ec50, ec50) == pytest.approx(50.0)
    assert logistic_dose_response(0, ec50) == pytest.approx(0.0)
    assert logistic_dose_response(2 * ec50, ec50) == pytest.approx(100 * (2 / 3))
    assert logistic_dose_response(ec50, ec50, direction="decreasing") == pytest.approx(50.0)
    assert logistic_dose_response(0, ec50, direction="decreasing") == pytest.approx(100.0)
    assert logistic_dose_response(2 * ec50, ec50, direction="decreasing") == pytest.approx(100 / 3)
    midpoint = logistic_dose_response(
        Q_(1000, "nM"), Q_(1, "uM"), bottom=Q_(0, "%"), top=Q_(100, "%"), return_unit="%"
    )
    assert midpoint.magnitude == pytest.approx(50.0)
    assert midpoint.is_compatible_with("percent")
    quantity = logistic_dose_response(
        Q_(1, "uM"), Q_(1, "uM"), bottom=Q_(0, "mV"), top=Q_(100, "mV"), return_unit="V"
    )
    assert quantity.magnitude == pytest.approx(0.05)
    assert quantity.is_compatible_with("mV")
    # Changing bottom/top scale and a non-unit slope preserves the midpoint property.
    assert logistic_dose_response(ec50, ec50, hill_slope=3, bottom=10, top=20) == pytest.approx(15.0)
    assert logistic_dose_response(0.1 * ec50, ec50) == pytest.approx(100 * (0.1 / 1.1))
    with pytest.raises(ValueError):
        logistic_dose_response(-1, ec50)
    with pytest.raises(ValueError):
        logistic_dose_response(ec50, 0)
    with pytest.raises(ValueError):
        logistic_dose_response(ec50, ec50, hill_slope=0)
    with pytest.raises(ValueError):
        logistic_dose_response(ec50, ec50, top=0, bottom=0)
    with pytest.raises(ValueError):
        logistic_dose_response(ec50, ec50, direction="sideways")
    with pytest.raises(ValueError):
        logistic_dose_response(ec50, ec50, bottom=100, top=0)
    with pytest.raises(UnitError):
        logistic_dose_response(Q_(1, "mol/L"), Q_(1, "mmol/L"), bottom=Q_(0, "mV"), top=100)


def test_first_order_decay_and_half_life_units():
    assert first_order_decay(100, 0.1, 30) == pytest.approx(100 * math.exp(-3))
    result = first_order_decay(
        Q_(100, "mg/L"), Q_(0.1, "1/hour"), Q_(30, "min")
    )
    assert result == pytest.approx(100 * math.exp(-0.05))
    in_ug = first_order_decay(
        Q_(100, "mg/L"), Q_(0.1, "1/hour"), Q_(30, "min"), return_unit="ug/mL"
    )
    assert in_ug.magnitude == pytest.approx(100 * math.exp(-0.05))
    assert in_ug.is_compatible_with("g/L")
    assert first_order_decay(100, 0.1, 0) == pytest.approx(100.0)
    assert first_order_decay(0, 1, 5) == 0
    with pytest.raises(ValueError):
        first_order_decay(100, 0, 1)
    with pytest.raises(ValueError):
        first_order_decay(100, 0.1, -1)
    with pytest.raises(ValueError):
        first_order_decay(-1, 0.1, 1)
    assert half_life_from_rate_constant(0.1) == pytest.approx(math.log(2) / 0.1)
    minutes = half_life_from_rate_constant(Q_(0.1, "1/hour"), return_unit="min")
    assert minutes.magnitude == pytest.approx(math.log(2) / 0.1 * 60)
    assert minutes.is_compatible_with("s")
    assert half_life_from_rate_constant(0.1, time_unit="day") == pytest.approx(math.log(2) / 0.1)
    with pytest.raises(ValueError):
        half_life_from_rate_constant(0)
    with pytest.raises(UnitMismatchError):
        half_life_from_rate_constant(0.1, time_unit="meter")
