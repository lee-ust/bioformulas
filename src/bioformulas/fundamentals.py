"""Core equations used across cell biology, biochemistry, and physiology."""

from __future__ import annotations

import math
from typing import Any

from pint.errors import DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError

from .units import (
    Quantity,
    UnitError,
    UnitMismatchError,
    _absolute_temperature,
    _as_magnitude,
    _finish,
    _real,
    _response_bounds,
    _source_magnitude,
)

GAS_CONSTANT = 8.31446261815324  # J mol^-1 K^-1
FARADAY_CONSTANT = 96485.3321233100184  # C mol^-1

__all__ = [
    "nernst_equation",
    "goldman_hodgkin_katz_potential",
    "henderson_hasselbalch",
    "buffer_ratio",
    "michaelis_menten",
    "hill_equation",
    "catalytic_efficiency",
    "enzyme_turnover_number",
    "gibbs_free_energy",
    "delta_g_from_equilibrium_constant",
    "equilibrium_constant_from_delta_g",
    "arrhenius_equation",
    "osmotic_pressure",
    "fick_first_law",
    "poiseuille_flow",
    "q10_temperature_response",
]


def nernst_equation(
    concentration_outside: Any,
    concentration_inside: Any,
    *,
    charge: float = 1.0,
    temperature: Any = 310.15,
    orientation: str = "outside_over_inside",
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate an equilibrium (Nernst) potential for one permeant ion.

    ``E = (R T / z F) ln([ion]_outside / [ion]_inside)``.

    Parameters
    ----------
    concentration_outside, concentration_inside:
        Positive ion concentrations or activities in mol/L (or a compatible
        quantity such as ``Q_(140, "mmol/L")``).
    charge:
        Ion valence, for example +1 for K+ or -1 for Cl-. Must be non-zero.
    temperature:
        Absolute temperature in kelvin (default 310.15 K = 37 C). A quantity
        such as ``Q_(25, "degC")`` is converted automatically.
    orientation:
        ``"outside_over_inside"`` (default) or ``"inside_over_outside"``.
        The latter reverses the sign of the predicted potential.
    return_unit:
        Optional unit for the returned ``pint.Quantity``, for example ``"mV"``.
        With the default ``None``, a float in volts is returned.

    Returns
    -------
    float or pint.Quantity
        Equilibrium potential of the inside relative to the outside, in volts
        unless ``return_unit`` is supplied.

    Notes
    -----
    Ideal behaviour is assumed: concentrations approximate activities, the
    membrane is selectively permeable to this ion, and only this ion sets the
    potential. With 140 mM outside and 5 mM inside at 37 C this gives about
    +0.0891 V for a monovalent cation. The sign is the inside potential relative
    to outside; a physiological K+ gradient (high inside, low outside) gives a
    negative equilibrium potential by the same convention.
    """
    c_out = _as_magnitude(concentration_outside, "mol/L", "concentration_outside")
    c_in = _as_magnitude(concentration_inside, "mol/L", "concentration_inside")
    if c_out <= 0 or c_in <= 0:
        raise ValueError("Ion concentrations must be greater than zero.")
    z = _real(charge, "charge")
    if z == 0:
        raise ValueError("charge must be non-zero.")
    t = _absolute_temperature(temperature, "kelvin", "temperature")
    if t <= 0:
        raise ValueError("temperature must be above absolute zero.")
    if orientation == "outside_over_inside":
        ratio = c_out / c_in
    elif orientation == "inside_over_outside":
        ratio = c_in / c_out
    else:
        raise ValueError("orientation must be 'outside_over_inside' or 'inside_over_outside'.")
    potential = GAS_CONSTANT * t / (z * FARADAY_CONSTANT) * math.log(ratio)
    return _finish(potential, "volt", return_unit)


def goldman_hodgkin_katz_potential(
    permeability_na: Any,
    permeability_k: Any,
    permeability_cl: Any,
    concentration_na_outside: Any,
    concentration_na_inside: Any,
    concentration_k_outside: Any,
    concentration_k_inside: Any,
    concentration_cl_outside: Any,
    concentration_cl_inside: Any,
    *,
    temperature: Any = 310.15,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate the GHK resting potential for Na+, K+, and Cl-.

    ``V = (R T / F) ln((P_Na[Na]_o + P_K[K]_o + P_Cl[Cl]_i) /
    (P_Na[Na]_i + P_K[K]_i + P_Cl[Cl]_o))``.

    Parameters
    ----------
    permeability_na, permeability_k, permeability_cl:
        Relative membrane permeabilities as non-negative numbers, or three
        mutually compatible quantities (for example cm/s). Only their relative
        values matter, so quantities are normalised internally.
    concentration_*:
        Molar concentrations in mol/L (or compatible quantities). Chloride is
        the anion and therefore enters the opposite side of the GHK ratio.
    temperature:
        Absolute temperature in kelvin (default 310.15 K).
    return_unit:
        Optional output unit such as ``"mV"``; otherwise volts are returned.

    Returns
    -------
    float or pint.Quantity
        Predicted resting membrane potential (inside relative to outside).

    Notes
    -----
    This is the constant-field GHK voltage equation assuming Na+, K+, and Cl-
    are the only significant permeant ions, with constant electric fields and
    ideal concentrations. It is a steady-state potential, not an equilibrium
    potential for a single ion.
    """
    permeabilities = [permeability_na, permeability_k, permeability_cl]
    names = ["permeability_na", "permeability_k", "permeability_cl"]
    quantity_count = sum(isinstance(p, Quantity) for p in permeabilities)
    if quantity_count not in (0, 3):
        raise UnitError("Pass pint Quantities for all three permeabilities, or bare numbers for all three.")
    if quantity_count == 3:
        # Convert to a common unit without dividing by a reference permeability:
        # P_Na may legitimately be zero or extremely small. Only the ratios to
        # the sum of permeabilities matter in GHK.
        common_unit = permeabilities[0].units
        try:
            relative = [float(p.to(common_unit).magnitude) for p in permeabilities]
        except (DimensionalityError, OffsetUnitCalculusError, UndefinedUnitError) as exc:
            raise UnitMismatchError(
                "permeability_na, permeability_k, and permeability_cl must have compatible units."
            ) from exc
        except (TypeError, ValueError) as exc:
            raise TypeError("Membrane permeabilities must be scalar quantities.") from exc
        if not all(math.isfinite(p) for p in relative):
            raise ValueError("Membrane permeabilities must be finite.")
    else:
        relative = [_real(p, name) for p, name in zip(permeabilities, names)]
    if any(p < 0 for p in relative):
        raise ValueError("Membrane permeabilities must not be negative.")
    total_p = sum(relative)
    if total_p <= 0:
        raise ValueError("At least one membrane permeability must be positive.")
    w_na, w_k, w_cl = (p / total_p for p in relative)

    na_o = _as_magnitude(concentration_na_outside, "mol/L", "concentration_na_outside")
    na_i = _as_magnitude(concentration_na_inside, "mol/L", "concentration_na_inside")
    k_o = _as_magnitude(concentration_k_outside, "mol/L", "concentration_k_outside")
    k_i = _as_magnitude(concentration_k_inside, "mol/L", "concentration_k_inside")
    cl_o = _as_magnitude(concentration_cl_outside, "mol/L", "concentration_cl_outside")
    cl_i = _as_magnitude(concentration_cl_inside, "mol/L", "concentration_cl_inside")
    if min(na_o, na_i, k_o, k_i, cl_o, cl_i) < 0:
        raise ValueError("Ion concentrations must not be negative.")
    t = _absolute_temperature(temperature, "kelvin", "temperature")
    if t <= 0:
        raise ValueError("temperature must be above absolute zero.")
    numerator = w_na * na_o + w_k * k_o + w_cl * cl_i
    denominator = w_na * na_i + w_k * k_i + w_cl * cl_o
    if numerator <= 0 or denominator <= 0:
        raise ValueError("The weighted external and internal ion totals must both be positive.")
    potential = GAS_CONSTANT * t / FARADAY_CONSTANT * math.log(numerator / denominator)
    return _finish(potential, "volt", return_unit)


def henderson_hasselbalch(
    pka: float,
    conjugate_base: Any,
    weak_acid: Any,
    *,
    temperature: Any = 298.15,
    pka_temperature_coefficient: Any = 0.0,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate buffer pH with the Henderson-Hasselbalch equation.

    ``pH = pKa + log10([conjugate base] / [weak acid])``.

    Parameters
    ----------
    pka:
        Acid dissociation constant as a dimensionless pKa value.
    conjugate_base, weak_acid:
        Positive molar concentrations in mol/L (or compatible quantities);
        both must use the same physical dimension.
    temperature:
        Absolute temperature in kelvin (default 298.15 K). It only changes the
        result when ``pka_temperature_coefficient`` is non-zero.
    pka_temperature_coefficient:
        Optional linear change in pKa per kelvin, in 1/K. The default 0 treats
        the supplied pKa as already valid at the chosen temperature. When it is
        non-zero, the supplied ``pka`` is the value at the 298.15 K anchor and
        the effective pKa is ``pka + coefficient * (temperature - 298.15 K)``.
        A measured or literature coefficient can be supplied, for example
        -0.0028 K^-1.
    return_unit:
        Optional dimensionless unit for the returned quantity; use the default
        for a plain pH value.

    Returns
    -------
    float or pint.Quantity
        Dimensionless pH on a plain-number return.

    Notes
    -----
    The relation assumes a single acid-base pair in dilute aqueous solution and
    activity coefficients near one. For a diprotic or polyprotic buffer, apply
    it to the relevant dissociation step. At equal base and acid concentrations,
    pH equals the effective pKa.
    """
    pka_value = _real(pka, "pka")
    base = _as_magnitude(conjugate_base, "mol/L", "conjugate_base")
    acid = _as_magnitude(weak_acid, "mol/L", "weak_acid")
    if base <= 0 or acid <= 0:
        raise ValueError("conjugate_base and weak_acid concentrations must be positive.")
    t = _absolute_temperature(temperature, "kelvin", "temperature")
    if t <= 0:
        raise ValueError("temperature must be above absolute zero.")
    coefficient = _as_magnitude(pka_temperature_coefficient, "1/K", "pka_temperature_coefficient")
    effective_pka = pka_value + coefficient * (t - 298.15)
    ph = effective_pka + math.log10(base / acid)
    return _finish(ph, "dimensionless", return_unit)


def buffer_ratio(
    ph: float,
    pka: float,
    *,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate the conjugate-base to weak-acid ratio at a given pH.

    ``[A-] / [HA] = 10 ** (pH - pKa)``.

    Parameters
    ----------
    ph, pka:
        Dimensionless pH and pKa values.
    return_unit:
        Optional unit for a returned ``pint.Quantity``; otherwise a float ratio
        is returned.

    Returns
    -------
    float or pint.Quantity
        Required ratio of conjugate base to weak acid. A pH one unit below pKa
        gives 0.1; one unit above gives 10.
    """
    ph_value = _real(ph, "ph")
    pka_value = _real(pka, "pka")
    try:
        ratio = 10.0 ** (ph_value - pka_value)
    except OverflowError as exc:
        raise ValueError("The requested pH - pKa difference is too large to represent.") from exc
    if ratio == 0.0:
        raise ValueError("The requested pH - pKa difference is too negative; the ratio underflows to zero.")
    return _finish(ratio, "dimensionless", return_unit)


def michaelis_menten(
    substrate: Any,
    vmax: Any,
    km: Any,
    *,
    inhibitor: Any = None,
    inhibitor_type: str = "competitive",
    ki: Any = None,
    ki_uncompetitive: Any = None,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate enzyme velocity with optional reversible inhibition.

    Without inhibition, ``v = Vmax [S] / (Km + [S])``.

    Parameters
    ----------
    substrate:
        Substrate concentration in mol/L (or compatible quantity), >= 0.
    vmax:
        Maximum velocity. Take a quantity such as µmol/min for automatic unit
        tracking; bare numbers use µmol/min.
    km:
        Michaelis constant in mol/L, > 0.
    inhibitor:
        Optional inhibitor concentration (mol/L). None or zero means no effect.
    inhibitor_type:
        ``"competitive"``, ``"uncompetitive"``, ``"noncompetitive"``, or
        ``"mixed"``. Defaults to competitive.
    ki:
        Inhibitor dissociation constant (mol/L), required when inhibitor > 0.
        For mixed inhibition this is the competitive (free-enzyme) Ki.
    ki_uncompetitive:
        Uncompetitive (enzyme-substrate complex) Ki for mixed inhibition;
        required when ``inhibitor_type="mixed"`` and inhibitor > 0.
    return_unit:
        Optional unit for the returned quantity. Without it, a float in vmax's
        unit is returned (µmol/min for a bare vmax).

    Returns
    -------
    float or pint.Quantity
        Steady-state reaction velocity in the same units as vmax.

    Notes
    -----
    In the mixed model, ``alpha = 1 + [I]/Ki`` and
    ``alpha' = 1 + [I]/Ki'``; Km is multiplied by alpha / alpha' and Vmax is
    divided by alpha'. Pure noncompetitive inhibition is the special case
    alpha = alpha'. These steady-state equations assume rapid equilibrium,
    no substrate inhibition or cooperativity, and an excess of substrate over
    enzyme.
    """
    allowed = {"competitive", "uncompetitive", "noncompetitive", "mixed"}
    if inhibitor_type not in allowed:
        raise ValueError(f"inhibitor_type must be one of {sorted(allowed)}.")
    s = _as_magnitude(substrate, "mol/L", "substrate")
    km_value = _as_magnitude(km, "mol/L", "km")
    if s < 0:
        raise ValueError("substrate must not be negative.")
    if km_value <= 0:
        raise ValueError("km must be greater than zero.")
    vmax_value, rate_unit = _source_magnitude(vmax, "umol/min", "vmax")
    if vmax_value < 0:
        raise ValueError("vmax must not be negative.")

    alpha = 1.0
    alpha_prime = 1.0
    if inhibitor is not None:
        inhibitor_value = _as_magnitude(inhibitor, "mol/L", "inhibitor")
        if inhibitor_value < 0:
            raise ValueError("inhibitor must not be negative.")
        if inhibitor_value > 0:
            if inhibitor_type == "mixed":
                if ki is None or ki_uncompetitive is None:
                    raise ValueError("Mixed inhibition requires both ki and ki_uncompetitive.")
            elif ki is None:
                raise ValueError(f"{inhibitor_type} inhibition requires ki when inhibitor is present.")
            ki_comp = _as_magnitude(ki, "mol/L", "ki")
            if ki_comp <= 0:
                raise ValueError("ki must be greater than zero.")
            alpha = 1.0 + inhibitor_value / ki_comp
            if inhibitor_type == "competitive":
                alpha_prime = 1.0
            elif inhibitor_type == "uncompetitive":
                # The inhibitor binds only the ES complex: free enzyme is
                # unaffected (alpha = 1), while both apparent Vmax and Km are
                # divided by alpha'.
                alpha = 1.0
                alpha_prime = 1.0 + inhibitor_value / ki_comp
            elif inhibitor_type == "noncompetitive":
                alpha_prime = alpha
            else:
                ki_uncomp = _as_magnitude(ki_uncompetitive, "mol/L", "ki_uncompetitive")
                if ki_uncomp <= 0:
                    raise ValueError("ki_uncompetitive must be greater than zero.")
                alpha_prime = 1.0 + inhibitor_value / ki_uncomp

    effective_vmax = vmax_value / alpha_prime
    effective_km = km_value * alpha / alpha_prime
    velocity = effective_vmax * s / (effective_km + s)
    return _finish(velocity, rate_unit, return_unit)


def hill_equation(
    ligand: Any,
    half_saturation_constant: Any,
    hill_coefficient: float = 1.0,
    *,
    minimum: Any = 0.0,
    maximum: Any = 1.0,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate a normalised or scaled Hill binding/response curve.

    ``y = minimum + (maximum - minimum) * [L]^n / (Kd^n + [L]^n)``.

    Parameters
    ----------
    ligand:
        Free ligand concentration in mol/L (or compatible quantity), >= 0.
    half_saturation_constant:
        Ligand concentration at half-maximal response (Kd or EC50) in mol/L, > 0.
    hill_coefficient:
        Hill coefficient n, > 0. n = 1 gives a non-cooperative hyperbola.
    minimum, maximum:
        Lower and upper asymptotes. Both may be plain dimensionless numbers or
        both quantities with compatible response units. They must differ.
    return_unit:
        Optional output unit for the returned response quantity, compatible
        with the asymptote scale.

    Returns
    -------
    float or pint.Quantity
        Response at the supplied ligand concentration, in the scale of the
        asymptotes. It equals the midpoint when ligand == Kd.
    """
    ligand_value = _as_magnitude(ligand, "mol/L", "ligand")
    kd = _as_magnitude(half_saturation_constant, "mol/L", "half_saturation_constant")
    if ligand_value < 0:
        raise ValueError("ligand must not be negative.")
    if kd <= 0:
        raise ValueError("half_saturation_constant must be greater than zero.")
    n = _real(hill_coefficient, "hill_coefficient")
    if n <= 0:
        raise ValueError("hill_coefficient must be greater than zero.")
    low, high, response_unit = _response_bounds(minimum, maximum)
    if ligand_value == 0:
        fraction = 0.0
    elif ligand_value < kd:
        x = (ligand_value / kd) ** n
        fraction = x / (1.0 + x)
    else:
        x = (kd / ligand_value) ** n
        fraction = 1.0 / (1.0 + x)
    response = low + (high - low) * fraction
    return _finish(response, response_unit, return_unit)


def catalytic_efficiency(
    kcat: Any,
    km: Any,
    *,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate the catalytic efficiency ``kcat / Km``.

    Parameters
    ----------
    kcat:
        Turnover number in s^-1 (or compatible quantity such as min^-1), >= 0.
    km:
        Michaelis constant in mol/L (or compatible quantity), > 0.
    return_unit:
        Optional output unit, for example ``"1/(mmol/L)/s"`` is not required;
        the default float is in L mol^-1 s^-1.

    Returns
    -------
    float or pint.Quantity
        Catalytic efficiency in L mol^-1 s^-1 when returned as a plain number.
    """
    kcat_s = _as_magnitude(kcat, "1/s", "kcat")
    km_m = _as_magnitude(km, "mol/L", "km")
    if kcat_s < 0:
        raise ValueError("kcat must not be negative.")
    if km_m <= 0:
        raise ValueError("km must be greater than zero.")
    return _finish(kcat_s / km_m, "L/(mol*s)", return_unit)


def enzyme_turnover_number(
    vmax: Any,
    enzyme_concentration: Any,
    *,
    binding_sites: int = 1,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate turnover number from Vmax and active-site concentration.

    ``kcat = Vmax / ([E] * binding_sites)``.

    Parameters
    ----------
    vmax:
        Maximum volumetric reaction velocity in mol L^-1 s^-1 (or a compatible
        quantity such as µmol/(mL min)).
    enzyme_concentration:
        Enzyme-molecule concentration in mol/L, > 0. If you supply active-site
        concentration instead, leave ``binding_sites=1`` to avoid dividing by
        the number of sites twice.
    binding_sites:
        Number of catalytically equivalent active sites per enzyme molecule;
        a positive whole number. Default 1.
    return_unit:
        Optional output unit such as ``"1/min"``; otherwise s^-1.

    Returns
    -------
    float or pint.Quantity
        Turnover number in s^-1 when returned as a plain number.
    """
    rate = _as_magnitude(vmax, "mol/(L*s)", "vmax")
    enzyme = _as_magnitude(enzyme_concentration, "mol/L", "enzyme_concentration")
    sites = _real(binding_sites, "binding_sites")
    if rate < 0:
        raise ValueError("vmax must not be negative.")
    if enzyme <= 0:
        raise ValueError("enzyme_concentration must be greater than zero.")
    if sites <= 0 or not sites.is_integer():
        raise ValueError("binding_sites must be a positive whole number.")
    return _finish(rate / (enzyme * sites), "1/s", return_unit)


def gibbs_free_energy(
    delta_h: Any,
    temperature: Any,
    delta_s: Any,
    *,
    reaction_quotient: Any = None,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate Gibbs free energy from enthalpy, entropy, and reaction quotient.

    ``delta_g = delta_h - T * delta_s + R T ln(Q)``.

    Parameters
    ----------
    delta_h:
        Reaction enthalpy change in J/mol (or compatible quantity).
    temperature:
        Absolute temperature in kelvin (or compatible quantity), > 0.
    delta_s:
        Reaction entropy change in J mol^-1 K^-1 (or compatible quantity).
    reaction_quotient:
        Optional positive, dimensionless reaction quotient Q. When omitted, the
        standard-state free energy change (Q = 1) is returned.
    return_unit:
        Optional unit for the returned quantity, for example ``"J/mol"`` or
        ``"kcal/mol"``. The default return is in kJ/mol.

    Returns
    -------
    float or pint.Quantity
        Gibbs free energy change in kJ/mol by default.

    Notes
    -----
    At constant temperature and pressure, a negative value means the process is
    spontaneous in the forward direction under the stated conditions. Standard
    biochemical free energies may use a transformed standard state (pH 7); use
    tabulated values consistently with the reaction quotient you supply.
    """
    h = _as_magnitude(delta_h, "J/mol", "delta_h")
    t = _absolute_temperature(temperature, "kelvin", "temperature")
    s = _as_magnitude(delta_s, "J/(mol*K)", "delta_s")
    if t <= 0:
        raise ValueError("temperature must be above absolute zero.")
    delta_g_j = h - t * s
    if reaction_quotient is not None:
        q = _as_magnitude(reaction_quotient, "dimensionless", "reaction_quotient")
        if q <= 0:
            raise ValueError("reaction_quotient must be greater than zero.")
        delta_g_j += GAS_CONSTANT * t * math.log(q)
    return _finish(delta_g_j / 1000.0, "kJ/mol", return_unit)


def delta_g_from_equilibrium_constant(
    equilibrium_constant: Any,
    temperature: Any = 298.15,
    *,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate standard Gibbs free energy from an equilibrium constant.

    ``delta_g_standard = -R T ln(K)``.

    Parameters
    ----------
    equilibrium_constant:
        Positive, dimensionless thermodynamic equilibrium constant K.
    temperature:
        Absolute temperature in kelvin (default 298.15 K), > 0.
    return_unit:
        Optional output unit such as ``"J/mol"``; otherwise kJ/mol.

    Returns
    -------
    float or pint.Quantity
        Standard Gibbs free energy change in kJ/mol by default.
    """
    k = _as_magnitude(equilibrium_constant, "dimensionless", "equilibrium_constant")
    t = _absolute_temperature(temperature, "kelvin", "temperature")
    if k <= 0:
        raise ValueError("equilibrium_constant must be greater than zero.")
    if t <= 0:
        raise ValueError("temperature must be above absolute zero.")
    return _finish(-GAS_CONSTANT * t * math.log(k) / 1000.0, "kJ/mol", return_unit)


def equilibrium_constant_from_delta_g(
    delta_g: Any,
    temperature: Any = 298.15,
    *,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate an equilibrium constant from standard Gibbs free energy.

    ``K = exp(-delta_g_standard / (R T))``.

    Parameters
    ----------
    delta_g:
        Standard Gibbs free energy change in kJ/mol (or compatible quantity),
        for example ``Q_(-20, "kJ/mol")``.
    temperature:
        Absolute temperature in kelvin (default 298.15 K), > 0.
    return_unit:
        Optional dimensionless unit for the returned quantity; otherwise a
        plain float is returned.

    Returns
    -------
    float or pint.Quantity
        Dimensionless equilibrium constant.
    """
    dg_kj = _as_magnitude(delta_g, "kJ/mol", "delta_g")
    t = _absolute_temperature(temperature, "kelvin", "temperature")
    if t <= 0:
        raise ValueError("temperature must be above absolute zero.")
    try:
        k = math.exp(-dg_kj * 1000.0 / (GAS_CONSTANT * t))
    except OverflowError as exc:
        raise ValueError("The equilibrium constant is too large to represent as a float.") from exc
    if k == 0.0:
        raise ValueError("The equilibrium constant underflows to zero and cannot be represented as a float.")
    return _finish(k, "dimensionless", return_unit)


def arrhenius_equation(
    rate_constant_at_reference: Any,
    reference_temperature: Any,
    target_temperature: Any,
    activation_energy: Any,
    *,
    return_unit: str | None = None,
) -> float | Quantity:
    """Scale a rate constant to another temperature with the Arrhenius equation.

    ``k2 = k1 exp(-Ea/R * (1/T2 - 1/T1))``.

    Parameters
    ----------
    rate_constant_at_reference:
        Rate constant measured at the reference temperature, >= 0. A quantity
        may use any rate-constant unit; bare numbers use s^-1.
    reference_temperature, target_temperature:
        Absolute temperatures in kelvin (default interpretation for bare
        numbers); quantities in degC are converted to kelvin.
    activation_energy:
        Activation energy in J/mol (or compatible quantity such as kJ/mol), >= 0.
    return_unit:
        Optional output unit, for example ``"1/min"``; otherwise the result is
        expressed in the same unit as ``rate_constant_at_reference`` (s^-1 for
        bare input).

    Returns
    -------
    float or pint.Quantity
        Predicted rate constant at ``target_temperature``.

    Notes
    -----
    Assumes a constant activation energy over the temperature interval and a
    pre-exponential factor that is independent of temperature. This is an
    extrapolation when applied outside the measured temperature range.
    """
    rate_value, rate_unit = _source_magnitude(rate_constant_at_reference, "1/s", "rate_constant_at_reference")
    if rate_value < 0:
        raise ValueError("rate_constant_at_reference must not be negative.")
    t_ref = _absolute_temperature(reference_temperature, "kelvin", "reference_temperature")
    t_target = _absolute_temperature(target_temperature, "kelvin", "target_temperature")
    if t_ref <= 0 or t_target <= 0:
        raise ValueError("Temperatures must be above absolute zero.")
    ea = _as_magnitude(activation_energy, "J/mol", "activation_energy")
    if ea < 0:
        raise ValueError("activation_energy must not be negative.")
    try:
        factor = math.exp(-ea / GAS_CONSTANT * (1.0 / t_target - 1.0 / t_ref))
    except OverflowError as exc:
        raise ValueError("The predicted rate constant is too large to represent.") from exc
    return _finish(rate_value * factor, rate_unit, return_unit)


def osmotic_pressure(
    solute_concentration: Any,
    *,
    temperature: Any = 310.15,
    van_t_hoff_factor: float = 1.0,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate osmotic pressure with the van't Hoff equation.

    ``Pi = i C R T``, where C is the osmolar concentration of dissolved particles.

    Parameters
    ----------
    solute_concentration:
        Molar concentration of the solute in mol/L (before applying the
        dissociation factor), >= 0. For a 0.15 M NaCl solution use 0.15 and
        ``van_t_hoff_factor=2`` for complete dissociation.
    temperature:
        Absolute temperature in kelvin (default 310.15 K), > 0.
    van_t_hoff_factor:
        Effective number of particles per formula unit, > 0. Use 1 for a
        non-electrolyte, 2 for fully dissociated NaCl, and an empirical lower
        value for real physiological solutions.
    return_unit:
        Optional output unit such as ``"kPa"`` or ``"atm"``; otherwise pascals.

    Returns
    -------
    float or pint.Quantity
        Osmotic pressure in pascals by default.
    """
    concentration = _as_magnitude(solute_concentration, "mol/L", "solute_concentration")
    if concentration < 0:
        raise ValueError("solute_concentration must not be negative.")
    t = _absolute_temperature(temperature, "kelvin", "temperature")
    if t <= 0:
        raise ValueError("temperature must be above absolute zero.")
    i = _real(van_t_hoff_factor, "van_t_hoff_factor")
    if i <= 0:
        raise ValueError("van_t_hoff_factor must be greater than zero.")
    pressure = i * concentration * 1000.0 * GAS_CONSTANT * t
    return _finish(pressure, "Pa", return_unit)


def fick_first_law(
    diffusion_coefficient: Any,
    concentration_difference: Any,
    distance: Any,
    *,
    area: Any = None,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate steady-state diffusive flux with Fick's first law.

    ``J = -D * (C_far - C_near) / distance``. Multiplying by ``area`` gives the
    molar flow rate.

    Parameters
    ----------
    diffusion_coefficient:
        Diffusion coefficient D in m^2/s (or compatible quantity), >= 0.
    concentration_difference:
        Signed concentration difference C_far - C_near in mol/m^3 (or
        compatible quantity). Positive means concentration rises along the
        positive distance direction, so the flux is negative.
    distance:
        Separation between the two concentration points in metres (or
        compatible quantity), > 0.
    area:
        Optional cross-sectional area in m^2, > 0. If supplied, the result is
        molar flow (mol/s) rather than flux per unit area.
    return_unit:
        Optional output unit, for example ``"mmol/(m**2*s)"`` or ``"mmol/s"``.
        Otherwise the default is mol m^-2 s^-1 (or mol/s when area is given).

    Returns
    -------
    float or pint.Quantity
        Signed molar flux, or signed molar flow when area is supplied.
    """
    d = _as_magnitude(diffusion_coefficient, "m**2/s", "diffusion_coefficient")
    dc = _as_magnitude(concentration_difference, "mol/m**3", "concentration_difference")
    dx = _as_magnitude(distance, "m", "distance")
    if d < 0:
        raise ValueError("diffusion_coefficient must not be negative.")
    if dx <= 0:
        raise ValueError("distance must be greater than zero.")
    flux = -d * dc / dx
    if area is not None:
        a = _as_magnitude(area, "m**2", "area")
        if a <= 0:
            raise ValueError("area must be greater than zero.")
        return _finish(flux * a, "mol/s", return_unit)
    return _finish(flux, "mol/(m**2*s)", return_unit)


def poiseuille_flow(
    pressure_difference: Any,
    radius: Any,
    viscosity: Any,
    length: Any,
    *,
    return_unit: str | None = None,
) -> float | Quantity:
    """Calculate laminar flow through a cylindrical vessel (Hagen-Poiseuille).

    ``Q = pi * delta_P * r^4 / (8 * eta * L)``.

    Parameters
    ----------
    pressure_difference:
        Pressure drop along the vessel in Pa (or compatible quantity). The sign
        sets the flow direction.
    radius:
        Internal vessel radius in metres (or compatible quantity), > 0.
    viscosity:
        Dynamic fluid viscosity in Pa s (or compatible quantity), > 0.
    length:
        Vessel length in metres (or compatible quantity), > 0.
    return_unit:
        Optional output unit such as ``"mL/min"``; otherwise m^3/s.

    Returns
    -------
    float or pint.Quantity
        Volumetric flow rate in m^3/s by default.

    Notes
    -----
    Assumes a Newtonian fluid in steady, laminar, fully developed flow through a
    rigid circular tube with no slip at the wall. Flow scales with radius to
    the fourth power, so small measurement errors in radius matter greatly.
    """
    dp = _as_magnitude(pressure_difference, "Pa", "pressure_difference")
    r = _as_magnitude(radius, "m", "radius")
    eta = _as_magnitude(viscosity, "Pa*s", "viscosity")
    vessel_length = _as_magnitude(length, "m", "length")
    if r <= 0:
        raise ValueError("radius must be greater than zero.")
    if eta <= 0:
        raise ValueError("viscosity must be greater than zero.")
    if vessel_length <= 0:
        raise ValueError("length must be greater than zero.")
    flow = math.pi * dp * r**4 / (8.0 * eta * vessel_length)
    return _finish(flow, "m**3/s", return_unit)


def q10_temperature_response(
    rate_at_reference: Any,
    q10: float,
    temperature: Any,
    reference_temperature: Any = 20.0,
    *,
    temperature_unit: str = "degC",
    return_unit: str | None = None,
) -> float | Quantity:
    """Scale a biological rate for a temperature change using a Q10 coefficient.

    ``R(T) = R(T_ref) * Q10 ** ((T - T_ref) / 10 K)``.

    Parameters
    ----------
    rate_at_reference:
        Measured rate at ``reference_temperature``, >= 0. A quantity keeps its
        units; bare numbers use day^-1.
    q10:
        Temperature coefficient (dimensionless), > 0. It is the factor by which
        the rate changes over a 10 K increase. Typical biological values are
        about 2-3; the value is specific to the process and temperature range.
    temperature, reference_temperature:
        Absolute temperatures as pint Quantities, or bare numbers in
        ``temperature_unit``. Defaults to 20 C for the reference.
    temperature_unit:
        Unit for bare temperature values. Must be an absolute temperature unit
        such as ``"degC"`` or ``"kelvin"``; defaults to ``"degC"``.
    return_unit:
        Optional output unit compatible with the rate, for example
        ``"mg/(L*h)"``; otherwise the rate keeps its input unit (day^-1 if bare).

    Returns
    -------
    float or pint.Quantity
        Predicted rate at ``temperature``.
    """
    rate, rate_unit = _source_magnitude(rate_at_reference, "1/day", "rate_at_reference")
    if rate < 0:
        raise ValueError("rate_at_reference must not be negative.")
    coefficient = _real(q10, "q10")
    if coefficient <= 0:
        raise ValueError("q10 must be greater than zero.")
    t = _absolute_temperature(temperature, temperature_unit, "temperature")
    t_ref = _absolute_temperature(reference_temperature, temperature_unit, "reference_temperature")
    try:
        factor = coefficient ** ((t - t_ref) / 10.0)
        result = rate * factor
    except OverflowError as exc:
        raise ValueError("The Q10-scaled rate is too large to represent.") from exc
    return _finish(result, rate_unit, return_unit)
