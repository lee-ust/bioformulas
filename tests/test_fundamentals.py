import math

import pytest

from bioformulas import (
    Q_,
    UnitError,
    UnitMismatchError,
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
from bioformulas.fundamentals import FARADAY_CONSTANT, GAS_CONSTANT


def test_nernst_equation_units_sign_and_orientation():
    expected = GAS_CONSTANT * 310.15 / FARADAY_CONSTANT * math.log(140 / 5)
    assert nernst_equation(140, 5) == pytest.approx(expected)
    assert nernst_equation(Q_(140, "mmol/L"), Q_(5, "mmol/L")) == pytest.approx(expected)
    assert nernst_equation(140, 5, orientation="inside_over_outside") == pytest.approx(-expected)
    assert nernst_equation(5, 140, charge=-1) == pytest.approx(expected)
    result = nernst_equation(140, 5, return_unit="mV")
    assert result.is_compatible_with("mV")
    assert result.magnitude == pytest.approx(expected * 1000)
    # A Celsius quantity must be converted, not treated as 25 K.
    assert nernst_equation(140, 5, temperature=Q_(37, "degC")) == pytest.approx(expected)
    assert nernst_equation(140, 5, temperature=Q_(25, "degC")) < expected
    with pytest.raises(UnitMismatchError):
        nernst_equation(Q_(1, "g/L"), Q_(1, "mol/L"))
    with pytest.raises(ValueError):
        nernst_equation(0, 5)
    with pytest.raises(ValueError):
        nernst_equation(140, 5, charge=0)
    with pytest.raises(ValueError):
        nernst_equation(140, 5, orientation="sideways")


def test_goldman_hodgkin_katz_matches_manual_formula_and_scales():
    na_o, na_i = 145.0, 15.0
    k_o, k_i = 5.0, 140.0
    cl_o, cl_i = 110.0, 10.0
    p_na, p_k, p_cl = 0.04, 1.0, 0.45
    numerator = p_na * na_o + p_k * k_o + p_cl * cl_i
    denominator = p_na * na_i + p_k * k_i + p_cl * cl_o
    expected = GAS_CONSTANT * 310.15 / FARADAY_CONSTANT * math.log(numerator / denominator)
    args = (p_na, p_k, p_cl, na_o, na_i, k_o, k_i, cl_o, cl_i)
    assert goldman_hodgkin_katz_potential(*args) == pytest.approx(expected)
    scaled = (Q_(p_na, "cm/s"), Q_(p_k, "cm/s"), Q_(p_cl, "cm/s"), *args[3:])
    assert goldman_hodgkin_katz_potential(*scaled) == pytest.approx(expected)
    doubled = (2 * p_na, 2 * p_k, 2 * p_cl, *args[3:])
    assert goldman_hodgkin_katz_potential(*doubled) == pytest.approx(expected)
    mv = goldman_hodgkin_katz_potential(*args, return_unit="mV")
    assert mv.magnitude == pytest.approx(expected * 1000)
    assert mv.is_compatible_with("mV")
    with pytest.raises(UnitError):
        goldman_hodgkin_katz_potential(Q_(1, "cm/s"), 1, 1, *args[3:])
    with pytest.raises(UnitMismatchError):
        goldman_hodgkin_katz_potential(Q_(1, "s"), Q_(1, "m"), Q_(1, "s"), *args[3:])
    with pytest.raises(ValueError):
        goldman_hodgkin_katz_potential(0, 0, 0, *args[3:])


def test_henderson_hasselbalch_equimolar_and_temperature_adjustment():
    assert henderson_hasselbalch(7.2, 0.1, 0.1) == pytest.approx(7.2)
    assert henderson_hasselbalch(7.2, 0.2, 0.1) == pytest.approx(7.2 + math.log10(2))
    assert henderson_hasselbalch(
        7.2, Q_(100, "mmol/L"), Q_(50, "mmol/L")
    ) == pytest.approx(7.2 + math.log10(2))
    # A supplied pKa temperature coefficient shifts the effective pKa.
    adjusted = henderson_hasselbalch(
        7.0, Q_(1, "mmol/L"), Q_(1, "mmol/L"),
        temperature=Q_(37, "degC"), pka_temperature_coefficient=-0.0028,
    )
    assert adjusted == pytest.approx(7.0 - 0.0028 * (310.15 - 298.15))
    with pytest.raises(ValueError):
        henderson_hasselbalch(7.0, 0, 1)
    with pytest.raises(UnitMismatchError):
        henderson_hasselbalch(7.0, Q_(1, "g/L"), Q_(1, "mol/L"))


def test_buffer_ratio_is_inverse_of_henderson_hasselbalch():
    assert buffer_ratio(7.2, 7.2) == pytest.approx(1.0)
    assert buffer_ratio(8.2, 7.2) == pytest.approx(10.0)
    assert buffer_ratio(6.2, 7.2) == pytest.approx(0.1)
    ph = henderson_hasselbalch(7.2, buffer_ratio(7.6, 7.2), 1.0)
    assert ph == pytest.approx(7.6)
    assert buffer_ratio(7.2, 7.2, return_unit="percent").magnitude == pytest.approx(100.0)


def test_michaelis_menten_without_and_with_inhibition():
    assert michaelis_menten(2, 10, 1) == pytest.approx(20 / 3)
    assert michaelis_menten(Q_(2, "mmol/L"), Q_(10, "umol/min"), Q_(1, "mmol/L")) == pytest.approx(20 / 3)
    nmol_per_s = michaelis_menten(
        Q_(2, "mmol/L"), Q_(10, "umol/min"), Q_(1, "mmol/L"), return_unit="nmol/s"
    )
    assert nmol_per_s.magnitude == pytest.approx((20 / 3) * 1000 / 60)
    assert nmol_per_s.is_compatible_with("mol/s")
    # Test each inhibition model explicitly.
    assert michaelis_menten(2, 10, 1, inhibitor=1, inhibitor_type="competitive", ki=1) == pytest.approx(5.0)
    assert michaelis_menten(2, 10, 1, inhibitor=1, inhibitor_type="uncompetitive", ki=1) == pytest.approx(4.0)
    assert michaelis_menten(2, 10, 1, inhibitor=1, inhibitor_type="noncompetitive", ki=1) == pytest.approx(10 / 3)
    assert michaelis_menten(
        2, 10, 1, inhibitor=1, inhibitor_type="mixed", ki=1, ki_uncompetitive=2
    ) == pytest.approx(4.0)
    assert michaelis_menten(2, 10, 1, inhibitor=0.0, inhibitor_type="competitive") == pytest.approx(20 / 3)
    with pytest.raises(ValueError):
        michaelis_menten(2, 10, 1, inhibitor=1, inhibitor_type="competitive")
    with pytest.raises(ValueError):
        michaelis_menten(2, 10, 1, inhibitor=1, inhibitor_type="mixed", ki=1)
    with pytest.raises(ValueError):
        michaelis_menten(2, 10, 1, inhibitor_type="allosteric", inhibitor=1, ki=1)
    with pytest.raises(UnitMismatchError):
        michaelis_menten(Q_(2, "g/L"), 10, 1)


def test_hill_equation_midpoint_scaling_and_units():
    assert hill_equation(1, 1, 1.7) == pytest.approx(0.5)
    assert hill_equation(0, 1, 3) == 0
    assert hill_equation(3, 1, 2, minimum=0, maximum=100) == pytest.approx(90.0)
    assert hill_equation(Q_(1, "uM"), Q_(1, "uM"), minimum=0.0, maximum=100.0) == pytest.approx(50.0)
    mv = hill_equation(
        1, 1, 1, minimum=Q_(0, "mV"), maximum=Q_(100, "mV"), return_unit="V"
    )
    assert mv.magnitude == pytest.approx(0.05)
    assert mv.is_compatible_with("mV")
    assert hill_equation(1, 1, minimum=0, maximum=1, return_unit="%").magnitude == pytest.approx(50.0)
    assert hill_equation(
        1, 1, minimum=Q_(0, "%"), maximum=Q_(100, "%"), return_unit="%"
    ).magnitude == pytest.approx(50.0)
    with pytest.raises(ValueError):
        hill_equation(1, 0)
    with pytest.raises(ValueError):
        hill_equation(1, 1, hill_coefficient=0)
    with pytest.raises(ValueError):
        hill_equation(1, 1, minimum=1, maximum=1)
    with pytest.raises(UnitError):
        hill_equation(1, 1, minimum=Q_(0, "mV"), maximum=1)


def test_catalytic_efficiency_and_turnover_units():
    assert catalytic_efficiency(100, 1e-3) == pytest.approx(100_000.0)
    assert catalytic_efficiency(Q_(6000, "1/min"), Q_(1, "mmol/L")) == pytest.approx(100_000.0)
    efficiency = catalytic_efficiency(100, 1e-3, return_unit="1/(mmol/L)/s")
    assert efficiency.magnitude == pytest.approx(100.0)
    assert efficiency.is_compatible_with("L/(mol*s)")
    assert enzyme_turnover_number(Q_(10, "umol/(L*min)"), Q_(1, "umol/L")) == pytest.approx(1 / 6)
    kcat = enzyme_turnover_number(
        Q_(10, "umol/(L*min)"), Q_(1, "umol/L"), binding_sites=2, return_unit="1/min"
    )
    assert kcat.magnitude == pytest.approx(5.0)
    assert kcat.is_compatible_with("1/min")
    with pytest.raises(ValueError):
        enzyme_turnover_number(10, 1, binding_sites=0)
    with pytest.raises(ValueError):
        catalytic_efficiency(100, 0)


def test_gibbs_free_energy_and_equilibrium_round_trip():
    assert gibbs_free_energy(-100_000, 300, -200) == pytest.approx(-40.0)
    assert gibbs_free_energy(Q_(-100, "kJ/mol"), Q_(26.85, "degC"), Q_(-0.2, "kJ/(mol*K)")) == pytest.approx(-40.0)
    with_q = gibbs_free_energy(-100_000, 300, -200, reaction_quotient=0.01)
    expected = (-40_000 + GAS_CONSTANT * 300 * math.log(0.01)) / 1000
    assert with_q == pytest.approx(expected)
    in_joules = gibbs_free_energy(-100_000, 300, -200, return_unit="J/mol")
    assert in_joules.magnitude == pytest.approx(-40_000)
    assert in_joules.is_compatible_with("kJ/mol")
    assert delta_g_from_equilibrium_constant(1.0) == pytest.approx(0.0)
    assert delta_g_from_equilibrium_constant(math.e, 298.15) == pytest.approx(-GAS_CONSTANT * 298.15 / 1000)
    assert equilibrium_constant_from_delta_g(0.0) == pytest.approx(1.0)
    original = 1234.5
    dg = delta_g_from_equilibrium_constant(original, 310.15)
    assert equilibrium_constant_from_delta_g(dg, 310.15) == pytest.approx(original)
    with pytest.raises(ValueError):
        delta_g_from_equilibrium_constant(0)
    with pytest.raises(ValueError):
        gibbs_free_energy(0, 0, 0)


def test_arrhenius_equation_temperature_units_and_scaling():
    t1, t2 = 300.0, 310.0
    ea = GAS_CONSTANT * math.log(2.0) * t1 * t2 / (t2 - t1)
    assert arrhenius_equation(0.1, t1, t2, ea) == pytest.approx(0.2)
    q = arrhenius_equation(
        Q_(0.1, "1/s"), Q_(26.85, "degC"), Q_(36.85, "degC"), Q_(ea / 1000, "kJ/mol"), return_unit="1/min"
    )
    assert q.magnitude == pytest.approx(12.0)
    assert q.is_compatible_with("1/min")
    assert arrhenius_equation(0.1, t1, t2, 0) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        arrhenius_equation(0.1, t1, t2, -1)
    with pytest.raises(UnitMismatchError):
        arrhenius_equation(0.1, t1, t2, Q_(1, "J"))


def test_osmotic_pressure_units_and_dissociation_factor():
    one_particle = 0.15 * 1000 * GAS_CONSTANT * 310.15
    assert osmotic_pressure(0.15) == pytest.approx(one_particle)
    assert osmotic_pressure(0.15, van_t_hoff_factor=2) == pytest.approx(2 * one_particle)
    kpa = osmotic_pressure(0.15, van_t_hoff_factor=2, return_unit="kPa")
    assert kpa.magnitude == pytest.approx(2 * one_particle / 1000)
    assert kpa.is_compatible_with("kPa")
    with pytest.raises(ValueError):
        osmotic_pressure(0.15, van_t_hoff_factor=0)
    with pytest.raises(UnitMismatchError):
        osmotic_pressure(Q_(1, "g/L"))


def test_fick_first_law_flux_flow_sign_and_units():
    # Concentration falls by 2 mol/m3 over 1 cm in the +x direction.
    flux = fick_first_law(2e-9, -2.0, 0.01)
    assert flux == pytest.approx(4e-7)
    assert fick_first_law(Q_(2e-9, "m**2/s"), Q_(-2, "mol/m**3"), Q_(1, "cm")) == pytest.approx(4e-7)
    flow = fick_first_law(2e-9, -2.0, 0.01, area=Q_(5, "cm**2"))
    assert flow == pytest.approx(4e-7 * 5e-4)
    assert fick_first_law(2e-9, -2.0, 0.01, area=5e-4, return_unit="umol/s").magnitude == pytest.approx(2e-10 * 1e6)
    assert fick_first_law(2e-9, 2.0, 0.01) == pytest.approx(-4e-7)
    with pytest.raises(ValueError):
        fick_first_law(2e-9, -2.0, 0)
    with pytest.raises(ValueError):
        fick_first_law(-1, -2.0, 0.01)
    with pytest.raises(UnitMismatchError):
        fick_first_law(Q_(1, "m/s"), -2.0, 0.01)


def test_poiseuille_flow_and_unit_conversion():
    expected = math.pi * 100 * (0.001**4) / (8 * 0.001 * 0.1)
    assert poiseuille_flow(100, 0.001, 0.001, 0.1) == pytest.approx(expected)
    q = poiseuille_flow(
        Q_(100, "Pa"), Q_(1, "mm"), Q_(1, "mPa*s"), Q_(10, "cm"), return_unit="mL/min"
    )
    assert q.magnitude == pytest.approx(expected * 1e6 * 60)
    assert q.is_compatible_with("mL/min")
    assert poiseuille_flow(-100, 0.001, 0.001, 0.1) == pytest.approx(-expected)
    with pytest.raises(ValueError):
        poiseuille_flow(100, 0, 0.001, 0.1)
    with pytest.raises(ValueError):
        poiseuille_flow(100, 0.001, -1, 0.1)


def test_q10_temperature_response_and_absolute_temperature_handling():
    assert q10_temperature_response(10, 2.0, 30, 20) == pytest.approx(20.0)
    assert q10_temperature_response(10, 2.0, 10, 20) == pytest.approx(5.0)
    rate = q10_temperature_response(
        Q_(10, "mg/(L*day)"), 2.0, Q_(30, "degC"), Q_(20, "degC"), return_unit="mg/(L*h)"
    )
    assert rate.magnitude == pytest.approx(20.0 / 24.0)
    assert rate.is_compatible_with("mg/(L*h)")
    assert q10_temperature_response(0, 2.0, 30, 20) == 0
    with pytest.raises(ValueError):
        q10_temperature_response(10, 0, 30, 20)
    with pytest.raises(UnitMismatchError):
        q10_temperature_response(10, 2.0, Q_(10, "delta_degC"), Q_(20, "delta_degC"))
    with pytest.raises(UnitMismatchError):
        q10_temperature_response(10, 2.0, 30, 20, temperature_unit="meter")


def test_scientific_review_edge_cases_for_units_and_underflow():
    # GHK must work with a zero quantity permeability, not divide by it.
    args = (0.0, 1.0, 0.1, 140.0, 10.0, 4.0, 140.0, 110.0, 10.0)
    assert goldman_hodgkin_katz_potential(*args) == pytest.approx(-0.0910802294, rel=1e-7)
    assert goldman_hodgkin_katz_potential(
        Q_(0.0, "cm/s"), Q_(1.0, "cm/s"), Q_(0.1, "cm/s"), *args[3:]
    ) == pytest.approx(goldman_hodgkin_katz_potential(*args))
    # A tiny non-zero quantity permeability also must not overflow a ratio.
    tiny = goldman_hodgkin_katz_potential(
        Q_(1e-320, "cm/s"), Q_(1.0, "cm/s"), Q_(0.1, "cm/s"), *args[3:]
    )
    assert tiny == pytest.approx(goldman_hodgkin_katz_potential(*args))

    # Infinite quantities and delta-temperature quantities are rejected for
    # absolute-temperature parameters.
    with pytest.raises(ValueError):
        q10_temperature_response(10, 2.0, Q_(float("inf"), "K"), 20)
    with pytest.raises(UnitMismatchError):
        gibbs_free_energy(-100_000, Q_(10, "delta_degC"), -200)
    with pytest.raises(UnitMismatchError):
        nernst_equation(140, 5, temperature=Q_(10, "delta_degC"))
    with pytest.raises(ValueError):
        henderson_hasselbalch(7.0, 1, 1, temperature=-10.0, pka_temperature_coefficient=0.01)
    with pytest.raises(ValueError):
        henderson_hasselbalch(7.0, 1, 1, temperature=Q_(-300, "degC"))

    # Strictly positive quantities must not silently underflow to zero.
    with pytest.raises(ValueError):
        equilibrium_constant_from_delta_g(2000.0)
    with pytest.raises(ValueError):
        buffer_ratio(-400.0, 0.0)

    # Dimensionless quantities are accepted wherever a dimensionless scalar is
    # expected, not only where a physical quantity is expected.
    assert hill_equation(1, 1, hill_coefficient=Q_(2.0, "")) == pytest.approx(0.5)
    assert buffer_ratio(7.0, 7.0) == 1.0
