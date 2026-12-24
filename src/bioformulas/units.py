"""Unit handling shared by the public formula functions.

Every formula accepts either a plain number in its documented canonical unit or
a :class:`pint.Quantity`.  A quantity is converted to the canonical unit before
the calculation, so incompatible dimensions fail loudly instead of silently
producing a meaningless result.  By default formulas return a plain ``float``;
pass ``return_unit="..."`` to receive a :class:`pint.Quantity` instead.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np
from pint import UnitRegistry
from pint.errors import DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError

ureg = UnitRegistry()
"""The unit registry used by bioformulas."""

# Common biological count units are dimensionless, but giving them names lets
# quantities such as ``Q_(1e5, "cells/mL")`` and ``Q_(250, "CFU/mL")`` be used
# and converted to per-volume units without special cases in each formula.
for _biological_count_definition in (
    "cell = [] = cells",
    "CFU = [] = cfu",
    "copy = [] = copies",
    "individual = [] = individuals",
    "organism = [] = organisms",
):
    ureg.define(_biological_count_definition)

Quantity = ureg.Quantity


class UnitError(ValueError):
    """Base class for input-unit problems."""


class UnitMismatchError(UnitError):
    """Raised when a value has an incompatible or unknown unit."""


def _real(value: Any, name: str) -> float:
    """Return a finite float; dimensionless quantities are also accepted."""
    if isinstance(value, Quantity):
        try:
            value = float(value.to("dimensionless").magnitude)
        except (DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError) as exc:
            raise UnitMismatchError(
                f"{name} must be a dimensionless quantity or a real number; got {value!r}."
            ) from exc
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a scalar value.") from exc
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number or a pint Quantity; got {type(value).__name__}.")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite; got {value!r}.")
    return result


def _as_magnitude(value: Any, unit: str, name: str) -> float:
    """Convert a value to ``unit`` and return its finite float magnitude."""
    if isinstance(value, Quantity):
        try:
            converted = value.to(unit)
        except (DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError) as exc:
            raise UnitMismatchError(
                f"{name} must be compatible with '{unit}'; got {value!r}."
            ) from exc
        try:
            magnitude = float(converted.magnitude)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a scalar quantity, not an array.") from exc
        if not math.isfinite(magnitude):
            raise ValueError(f"{name} must be finite; got {value!r}.")
        return magnitude
    return _real(value, name)


def _finish(value: float, unit: str | Any, return_unit: str | None = None) -> float | Quantity:
    """Return a float in the canonical unit or a converted pint Quantity."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"The formula produced a non-finite result ({value!r}). Check the inputs.")
    if return_unit is None:
        return value
    try:
        target = ureg.Unit(return_unit)
        return ureg.Quantity(value, unit).to(target)
    except (DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError, TypeError) as exc:
        raise UnitMismatchError(
            f"return_unit={return_unit!r} is not compatible with the result unit '{unit}'."
        ) from exc


def _source_magnitude(value: Any, fallback_unit: str, name: str) -> tuple[float, Any]:
    """Return a magnitude and the unit in which that magnitude is expressed."""
    if isinstance(value, Quantity):
        try:
            magnitude = float(value.magnitude)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be a scalar quantity, not an array.") from exc
        if not math.isfinite(magnitude):
            raise ValueError(f"{name} must be finite; got {value!r}.")
        return magnitude, value.units
    return _real(value, name), ureg.Unit(fallback_unit)


def _ratio(numerator: Any, denominator: Any, numerator_name: str, denominator_name: str) -> float:
    """Divide two bare numbers or two mutually compatible quantities."""
    numerator_is_q = isinstance(numerator, Quantity)
    denominator_is_q = isinstance(denominator, Quantity)
    if numerator_is_q != denominator_is_q:
        raise UnitError(
            f"Pass pint Quantities for both {numerator_name} and {denominator_name}, "
            "or plain numbers for both; mixing them is ambiguous."
        )
    if numerator_is_q:
        try:
            ratio = (numerator / denominator).to("dimensionless").magnitude
        except (DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError) as exc:
            raise UnitMismatchError(
                f"{numerator_name} and {denominator_name} must have compatible units; "
                f"got {numerator!r} and {denominator!r}."
            ) from exc
        try:
            result = float(ratio)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{numerator_name} and {denominator_name} must be scalar quantities.") from exc
        if not math.isfinite(result):
            raise ValueError(f"{numerator_name} and {denominator_name} must produce a finite ratio.")
        return result
    return _real(numerator, numerator_name) / _real(denominator, denominator_name)


def _absolute_temperature(value: Any, temperature_unit: str, name: str) -> float:
    """Return an absolute temperature in kelvin.

    Bare values are interpreted in ``temperature_unit``; quantities are converted
    directly to kelvin.  Delta-temperature units and temperatures below absolute
    zero are rejected.
    """
    def is_delta_unit(unit: Any) -> bool:
        return any(str(key).lower().startswith("delta_") for key in unit._units)

    if isinstance(value, Quantity):
        if is_delta_unit(value.units):
            raise UnitMismatchError(
                f"{name} must be an absolute temperature, not a temperature difference; got {value!r}."
            )
        try:
            magnitude = float(value.to("kelvin").magnitude)
        except (DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError) as exc:
            raise UnitMismatchError(f"{name} must be an absolute temperature; got {value!r}.") from exc
    else:
        magnitude = _real(value, name)
        try:
            if is_delta_unit(ureg.Unit(temperature_unit)):
                raise UnitMismatchError(
                    f"{name}: temperature_unit={temperature_unit!r} must be an absolute temperature unit, "
                    "not a delta-temperature unit."
                )
            magnitude = float(ureg.Quantity(magnitude, temperature_unit).to("kelvin").magnitude)
        except (DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError) as exc:
            raise UnitMismatchError(
                f"{name}: temperature_unit={temperature_unit!r} must be an absolute temperature unit."
            ) from exc
    if not math.isfinite(magnitude):
        raise ValueError(f"{name} must be finite.")
    if magnitude < 0:
        raise ValueError(f"{name} must be at or above absolute zero.")
    return magnitude


def _reciprocal_unit(time_unit: str) -> Any:
    """Return the reciprocal of a validated time unit as a structural unit."""
    return ureg.Unit(time_unit) ** -1


def _count(value: Any, name: str) -> int:
    """Validate a non-negative whole-number count."""
    number = _real(value, name)
    if number < 0 or not number.is_integer():
        raise ValueError(f"{name} must be a non-negative whole number; got {value!r}.")
    return int(number)


def _vector(values: Any, name: str, *, allow_zeros: bool = True) -> np.ndarray:
    """Return a finite one-dimensional float array with non-negative entries."""
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a one-dimensional sequence of real numbers.") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got {array.ndim} dimensions.")
    if array.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(array < 0):
        raise ValueError(f"{name} must not contain negative values.")
    if not allow_zeros and np.any(array <= 0):
        raise ValueError(f"{name} must contain positive values only.")
    return array


def _diversity_base(base: str | float) -> float:
    """Resolve a logarithm base for diversity indices."""
    if isinstance(base, str):
        key = base.strip().lower()
        if key in {"e", "ln"}:
            return math.e
        if key == "2":
            return 2.0
        if key == "10":
            return 10.0
        raise ValueError("base must be 'e', '2', '10', or a number greater than 0 and not equal to 1.")
    number = _real(base, "base")
    if number <= 0 or number == 1:
        raise ValueError("base must be greater than 0 and not equal to 1.")
    return number


def _time_unit(time_unit: str) -> str:
    """Validate a time-unit string and return it without surrounding whitespace."""
    if not isinstance(time_unit, str) or not time_unit.strip():
        raise UnitMismatchError("time_unit must be a non-empty time unit such as 'hour', 'min', or 'day'.")
    text = time_unit.strip()
    try:
        unit = ureg.Unit(text)
        is_time = unit.dimensionality == ureg.hour.dimensionality
    except (UndefinedUnitError, TypeError, ValueError) as exc:
        raise UnitMismatchError(f"time_unit={time_unit!r} is not a recognized time unit.") from exc
    if not is_time:
        raise UnitMismatchError(f"time_unit={time_unit!r} must have dimensions of time.")
    return text


def _response_bounds(bottom: Any, top: Any) -> tuple[float, float, Any]:
    """Validate and align the two asymptotes of a dose-response curve."""
    bottom_is_q = isinstance(bottom, Quantity)
    top_is_q = isinstance(top, Quantity)
    if bottom_is_q != top_is_q:
        raise UnitError("Pass pint Quantities for both bottom and top, or plain numbers for both.")
    if bottom_is_q:
        try:
            top_in_bottom_units = float(top.to(bottom.units).magnitude)
        except (DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError) as exc:
            raise UnitMismatchError(
                f"bottom and top must have compatible response units; got {bottom!r} and {top!r}."
            ) from exc
        try:
            bottom_value = float(bottom.magnitude)
        except (TypeError, ValueError) as exc:
            raise TypeError("bottom and top must be scalar quantities.") from exc
        if not (math.isfinite(bottom_value) and math.isfinite(top_in_bottom_units)):
            raise ValueError("bottom and top must be finite.")
        bottom_value, top_value, response_unit = bottom_value, top_in_bottom_units, bottom.units
    else:
        bottom_value = _real(bottom, "bottom")
        top_value = _real(top, "top")
        response_unit = ureg.dimensionless
    if bottom_value == top_value:
        raise ValueError("bottom and top (the lower and upper asymptotes) must differ.")
    return bottom_value, top_value, response_unit
