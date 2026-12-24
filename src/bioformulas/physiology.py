"""Human and mammalian physiology and pharmacology equations."""

from __future__ import annotations

import math
from typing import Any

from .units import (
    Quantity,
    _as_magnitude,
    _finish,
    _reciprocal_unit,
    _real,
    _response_bounds,
    _source_magnitude,
    _time_unit,
)

__all__ = [
    "cardiac_output",
    "mean_arterial_pressure",
    "alveolar_gas_equation",
    "logistic_dose_response",
    "first_order_decay",
    "half_life_from_rate_constant",
]


def cardiac_output(
    heart_rate: Any,
    stroke_volume: Any,
    *,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate cardiac output from heart rate and stroke volume.

    ``CO = heart_rate * stroke_volume``.

    Parameters
    ----------
    heart_rate:
        Ventricular rate in beats per minute (min^-1); may also be a quantity
        such as ``Q_(72, "1/min")``. Must be > 0.
    stroke_volume:
        Volume ejected per beat in mL (or a compatible quantity), >= 0.
    return_unit:
        Optional output unit such as ``"mL/min"``; otherwise L/min.

    Returns
    -------
    float or pint.Quantity
        Cardiac output in L/min by default.

    Notes
    -----
    Beat units are dimensionless in this calculation. This steady-state
    estimate assumes a constant rate and stroke volume over the measured
    interval; it is not a beat-to-beat integration.
    """
    hr = _as_magnitude(heart_rate, "1/min", "heart_rate")
    sv = _as_magnitude(stroke_volume, "mL", "stroke_volume")
    if hr <= 0:
        raise ValueError("heart_rate must be greater than zero.")
    if sv < 0:
        raise ValueError("stroke_volume must not be negative.")
    return _finish(hr * sv / 1000.0, "L/min", return_unit)


def mean_arterial_pressure(
    systolic_pressure: Any,
    diastolic_pressure: Any,
    *,
    systolic_weight: float = 1.0 / 3.0,
    return_unit: str | None = None,
) -> float | Quantity:
    """Estimate mean arterial pressure from systolic and diastolic pressures.

    ``MAP = diastolic + systolic_weight * (systolic - diastolic)``.

    Parameters
    ----------
    systolic_pressure, diastolic_pressure:
        Systolic and diastolic arterial pressures in mmHg (or compatible
        quantities), both > 0, with systolic >= diastolic.
    systolic_weight:
        Relative weight of the pulse pressure, 0 <= weight <= 1. The common
        shortcut uses 1/3, reflecting that diastole occupies roughly twice as
        much of the cardiac cycle as systole at resting heart rates. Default
        1/3.
    return_unit:
        Optional output unit such as ``"kPa"``; otherwise mmHg.

    Returns
    -------
    float or pint.Quantity
        Estimated mean arterial pressure in mmHg by default.

    Notes
    -----
    This is the standard pulse-pressure approximation, not a time integral of
    the arterial pressure waveform. It is less accurate at extremes of heart
    rate, vascular resistance, or waveform shape.
    """
    systolic = _as_magnitude(systolic_pressure, "mmHg", "systolic_pressure")
    diastolic = _as_magnitude(diastolic_pressure, "mmHg", "diastolic_pressure")
    weight = _real(systolic_weight, "systolic_weight")
    if systolic <= 0 or diastolic <= 0:
        raise ValueError("Blood pressures must be greater than zero.")
    if systolic < diastolic:
        raise ValueError("systolic_pressure must be greater than or equal to diastolic_pressure.")
    if not 0 <= weight <= 1:
        raise ValueError("systolic_weight must be between 0 and 1 inclusive.")
    mean_pressure = diastolic + weight * (systolic - diastolic)
    return _finish(mean_pressure, "mmHg", return_unit)


def alveolar_gas_equation(
    fio2: Any,
    *,
    atmospheric_pressure: Any = 760.0,
    arterial_co2: Any = 40.0,
    water_vapor_pressure: Any = 47.0,
    respiratory_quotient: float = 0.8,
    return_unit: str | None = None,
) -> float | Quantity:
    """Estimate alveolar oxygen tension with the simplified alveolar gas equation.

    ``PAO2 = FiO2 * (P_atm - P_H2O) - PaCO2 / R``.

    Parameters
    ----------
    fio2:
        Inspired oxygen fraction between 0 and 1 inclusive. For room air use
        0.21; a dimensionless quantity in percent is converted automatically
        (for example 21%). Hypoxic mixtures below 0.21 are permitted.
    atmospheric_pressure:
        Ambient barometric pressure in mmHg (or compatible quantity), > 0;
        default 760 mmHg at sea level.
    arterial_co2:
        Arterial carbon dioxide partial pressure PaCO2 in mmHg (or compatible
        quantity), >= 0; default 40 mmHg.
    water_vapor_pressure:
        Water vapour pressure in fully saturated inspired gas at body
        temperature, in mmHg (or compatible quantity), >= 0 and less than
        atmospheric_pressure. Default 47 mmHg (37 C).
    respiratory_quotient:
        Respiratory exchange ratio R = CO2 produced / O2 consumed, > 0;
        default 0.8. It is usually between 0.7 and 1.0 at rest but depends on
        diet and metabolism.
    return_unit:
        Optional pressure unit such as ``"kPa"``; otherwise mmHg.

    Returns
    -------
    float or pint.Quantity
        Estimated alveolar oxygen partial pressure in mmHg by default.

    Notes
    -----
    This is the simplified form at steady state; at high FiO2 the full
    alveolar gas equation includes a small correction term. The equation does
    not by itself predict arterial oxygen tension or oxygenation. It is an
    educational/physiological estimate, not a substitute for clinical judgment.
    Input combinations that yield a negative alveolar oxygen tension are
    rejected as outside the simplified equation's meaningful domain.
    """
    oxygen_fraction = _as_magnitude(fio2, "dimensionless", "fio2")
    p_atm = _as_magnitude(atmospheric_pressure, "mmHg", "atmospheric_pressure")
    p_co2 = _as_magnitude(arterial_co2, "mmHg", "arterial_co2")
    p_h2o = _as_magnitude(water_vapor_pressure, "mmHg", "water_vapor_pressure")
    rq = _real(respiratory_quotient, "respiratory_quotient")
    if not 0 <= oxygen_fraction <= 1:
        raise ValueError("fio2 must be a fraction between 0 and 1 (use a dimensionless quantity for percent).")
    if p_atm <= 0:
        raise ValueError("atmospheric_pressure must be greater than zero.")
    if p_h2o < 0 or p_h2o >= p_atm:
        raise ValueError("water_vapor_pressure must be at least 0 and less than atmospheric_pressure.")
    if p_co2 < 0:
        raise ValueError("arterial_co2 must not be negative.")
    if rq <= 0:
        raise ValueError("respiratory_quotient must be greater than zero.")
    pao2 = oxygen_fraction * (p_atm - p_h2o) - p_co2 / rq
    if pao2 < 0:
        raise ValueError(
            "These inputs give a negative alveolar oxygen tension; the simplified alveolar gas "
            "equation is outside its physically meaningful domain for this combination of FiO2, "
            "arterial CO2, and respiratory quotient."
        )
    return _finish(pao2, "mmHg", return_unit)


def logistic_dose_response(
    concentration: Any,
    ec50: Any,
    hill_slope: float = 1.0,
    *,
    bottom: Any = 0.0,
    top: Any = 100.0,
    direction: str = "increasing",
    return_unit: str | None = None,
) -> float | Quantity:
    """Evaluate a four-parameter logistic dose-response curve.

    For an increasing curve,
    ``E(C) = bottom + (top - bottom) * C^n / (EC50^n + C^n)``.
    For a decreasing curve the fraction is ``EC50^n / (EC50^n + C^n)``.

    Parameters
    ----------
    concentration:
        Agonist/drug concentration in mol/L (or compatible quantity), >= 0.
    ec50:
        Concentration producing a response halfway between the asymptotes
        (EC50 for increasing, IC50 for decreasing), in mol/L, > 0.
    hill_slope:
        Positive slope factor n, > 0. Larger values give a steeper transition;
        n = 1 is the standard logistic curve.
    bottom, top:
        Lower and upper response asymptotes; both are required and ``top``
        must be greater than ``bottom``. For an increasing curve, bottom is
        the zero-concentration response and top is the high-concentration
        asymptote. For a decreasing curve, top is the zero-concentration
        response and bottom is the high-concentration asymptote. Both may be
        plain numbers on a common response scale, or quantities with
        compatible units.
    direction:
        ``"increasing"`` (default) for activation or ``"decreasing"`` for
        inhibition.
    return_unit:
        Optional response unit compatible with the asymptote scale. For
        example, asymptotes 0 and 1 (or ``Q_(0, "%")`` and ``Q_(100, "%")``)
        combined with ``return_unit="%"`` give a percentage. Plain-number
        asymptotes 0 and 100 are on a dimensionless 0-100 scale, so converting
        that result to ``"%"`` would multiply it by 100 again. Without
        ``return_unit``, a plain number in the asymptote scale is returned.

    Returns
    -------
    float or pint.Quantity
        Predicted response at ``concentration``. It equals the midpoint of the
        asymptotes when concentration == ec50.

    Notes
    -----
    This is an empirical four-parameter log-logistic model; it does not imply a
    particular receptor mechanism. It assumes the response is monotonic in
    concentration and that the asymptotes are reached at sufficiently low and
    high concentrations. For a decreasing curve, ec50 is the IC50.
    """
    if direction not in {"increasing", "decreasing"}:
        raise ValueError("direction must be 'increasing' or 'decreasing'.")
    c = _as_magnitude(concentration, "mol/L", "concentration")
    midpoint = _as_magnitude(ec50, "mol/L", "ec50")
    n = _real(hill_slope, "hill_slope")
    if c < 0:
        raise ValueError("concentration must not be negative.")
    if midpoint <= 0:
        raise ValueError("ec50 must be greater than zero.")
    if n <= 0:
        raise ValueError("hill_slope must be greater than zero.")
    low, high, response_unit = _response_bounds(bottom, top)
    if high <= low:
        raise ValueError("top must be greater than bottom for either direction.")
    if c == 0:
        fraction = 0.0
    elif c <= midpoint:
        x = (c / midpoint) ** n
        fraction = x / (1.0 + x)
    else:
        x = (midpoint / c) ** n
        fraction = 1.0 / (1.0 + x)
    if direction == "decreasing":
        fraction = 1.0 - fraction
    response = low + (high - low) * fraction
    return _finish(response, response_unit, return_unit)


def first_order_decay(
    initial_amount: Any,
    elimination_rate_constant: Any,
    elapsed_time: Any,
    *,
    time_unit: str = "hour",
    return_unit: str | None = None,
) -> float | Quantity:
    """Project remaining amount under first-order (exponential) elimination.

    ``A(t) = A0 * exp(-k * t)``.

    Parameters
    ----------
    initial_amount:
        Initial amount or concentration, >= 0. Use a quantity such as mg/L to
        track its unit; bare numbers use that same arbitrary unit for the
        result.
    elimination_rate_constant:
        First-order elimination rate constant k in 1/time_unit (or compatible
        quantity such as 1/min), > 0.
    elapsed_time:
        Time after the initial amount in time_unit (or compatible quantity),
        >= 0.
    time_unit:
        Time unit used for bare k and elapsed_time and for conversion of
        quantities; default ``"hour"``.
    return_unit:
        Optional amount unit such as ``"ug/mL"``; otherwise the result is a
        float in initial_amount's unit.

    Returns
    -------
    float or pint.Quantity
        Remaining amount at ``elapsed_time``.

    Notes
    -----
    Assumes one-compartment kinetics, instantaneous mixing, and a constant
    clearance that is not saturated. For concentration-dependent (zero-order)
    elimination, this model is inappropriate.
    """
    time_unit = _time_unit(time_unit)
    amount, amount_unit = _source_magnitude(initial_amount, "1", "initial_amount")
    if amount < 0:
        raise ValueError("initial_amount must not be negative.")
    k = _as_magnitude(elimination_rate_constant, _reciprocal_unit(time_unit), "elimination_rate_constant")
    t = _as_magnitude(elapsed_time, time_unit, "elapsed_time")
    if k <= 0:
        raise ValueError("elimination_rate_constant must be greater than zero.")
    if t < 0:
        raise ValueError("elapsed_time must not be negative.")
    try:
        remaining = amount * math.exp(-k * t)
    except OverflowError as exc:
        raise ValueError("The projected amount is too large to represent.") from exc
    return _finish(remaining, amount_unit, return_unit)


def half_life_from_rate_constant(
    elimination_rate_constant: Any,
    *,
    time_unit: str = "hour",
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate first-order half-life from an elimination rate constant.

    ``t_half = ln(2) / k``.

    Parameters
    ----------
    elimination_rate_constant:
        First-order rate constant k in 1/time_unit (or compatible quantity such
        as 1/min), > 0.
    time_unit:
        Unit for bare k and for the default output; default ``"hour"``.
    return_unit:
        Optional output time unit such as ``"min"`` or ``"day"``; otherwise a
        float in time_unit.

    Returns
    -------
    float or pint.Quantity
        Time required for the amount to fall to half its current value.
        This is a property of the rate constant and is independent of the
        starting amount in first-order kinetics.
    """
    time_unit = _time_unit(time_unit)
    k = _as_magnitude(elimination_rate_constant, _reciprocal_unit(time_unit), "elimination_rate_constant")
    if k <= 0:
        raise ValueError("elimination_rate_constant must be greater than zero.")
    return _finish(math.log(2.0) / k, time_unit, return_unit)
